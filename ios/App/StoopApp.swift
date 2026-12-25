import SwiftUI
import UserNotifications

@main
struct StoopApp: App {
    @State private var conversation = Conversation.shared
    @State private var voice = Voice.shared

    var body: some Scene {
        WindowGroup { RootView(conversation: conversation, voice: voice) }
    }
}

extension Conversation {
    static let shared = Conversation()
}

struct RootView: View {
    let conversation: Conversation
    let voice: Voice
    @State private var agreed = Keep.agreed == Notice.text
    @State private var invitation: Invitation?
    @State private var trouble: String?
    @Environment(\.scenePhase) private var phase

    var body: some View {
        Group {
            if !agreed {
                NoticeView {
                    Keep.agreed = Notice.text
                    agreed = true
                }
            } else if conversation.mac == nil {
                PairView(trouble: trouble, open: open)
            } else {
                ConversationView(conversation: conversation, voice: voice)
            }
        }
        .onOpenURL(perform: open)
        #if DEBUG
        .task { await rehearse() }
        #endif
        .alert("Connect to this Mac?", isPresented: Binding(get: { invitation != nil && agreed }, set: { if !$0 { invitation = nil } }), presenting: invitation) { i in
            Button("Connect") { Task { await connect(i) } }
            Button("Cancel", role: .cancel) {}
        } message: { i in
            Text("\(i.hosts.first ?? "")\n\nWhat you ask and the pictures you send go to this Mac, and from there to GitHub Copilot. Only connect to a Mac of your own.")
        }
        .onChange(of: phase) {
            conversation.inFront = phase == .active
            if phase == .background, voice.listening { voice.stop() }
        }
        .onChange(of: conversation.working) { voice.stayAwake(conversation.working) }
    }

    #if DEBUG
    /// Goes where nobody can tap: connects by STOOP_LINK and asks STOOP_QUESTION
    /// about STOOP_PICTURE.
    private func rehearse() async {
        let env = ProcessInfo.processInfo.environment
        guard let i = env["STOOP_LINK"].flatMap(URL.init(string:)).flatMap(Invitation.init) else { return }
        (Keep.agreed, agreed) = (Notice.text, true)
        await connect(i)
        conversation.picture = env["STOOP_PICTURE"].flatMap { try? Data(contentsOf: URL(filePath: $0)) }.flatMap(Picture.ready)
        if let q = env["STOOP_QUESTION"] { conversation.ask(q) }
    }
    #endif

    private func open(_ url: URL) {
        invitation = Invitation(url)
        trouble = invitation == nil ? "This is not a code of Stoop." : nil
    }

    private func connect(_ i: Invitation) async {
        do {
            trouble = nil
            try await conversation.pair(i)
            _ = try? await UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound])
        } catch {
            trouble = error.localizedDescription
        }
    }
}

struct NoticeView: View {
    let accept: () -> Void

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    Text("This iPhone sends what you ask, and the pictures you choose, to your own Mac. From there they go to GitHub Copilot, an AI service, under your account. Personal data found in them is hidden first, but some can be missed.").bold()
                    ForEach(Array(Notice.paragraphs.enumerated()), id: \.offset) { Text($1) }
                }
                .padding()
            }
            .navigationTitle("Read this first")
            .safeAreaInset(edge: .bottom) {
                Button(action: accept) { Text("I Understand and Accept").frame(maxWidth: .infinity) }
                    .buttonStyle(.borderedProminent).controlSize(.large).padding().background(.bar)
            }
        }
    }
}

struct PairView: View {
    let trouble: String?
    let open: (URL) -> Void

    var body: some View {
        ContentUnavailableView {
            Label("Connect your Mac", systemImage: "desktopcomputer")
        } description: {
            Text("1. On your Mac, run  **stoop phone**  in Terminal.\n2. Point this iPhone’s Camera at the square code it shows, and open it in Stoop.")
            if let trouble { Text(trouble).foregroundStyle(.red) }
        } actions: {
            PasteButton(payloadType: String.self) { s in
                if let u = s.first.flatMap({ URL(string: $0.trimmingCharacters(in: .whitespacesAndNewlines)) }) { open(u) }
            }
            Text("or paste the link shown below the code").font(.footnote).foregroundStyle(.secondary)
        }
    }
}
