import PhotosUI
import SwiftUI

struct ConversationView: View {
    @Bindable var conversation: Conversation
    @Bindable var voice: Voice
    @State private var text = ""
    @State private var chosen: PhotosPickerItem?
    @State private var asksToForget = false
    @FocusState private var typing: Bool

    var body: some View {
        NavigationStack {
            ScrollView {
                LazyVStack(spacing: 14) {
                    if conversation.entries.isEmpty {
                        ContentUnavailableView("What should your Mac do?", systemImage: "waveform", description: Text("Tap the microphone and say it, or add a screenshot and ask about it."))
                    }
                    ForEach(conversation.entries) { EntryView(entry: $0) }
                    if let r = conversation.risk { RiskView(conversation: conversation, risk: r) }
                    if conversation.working { WorkingView(conversation: conversation) }
                }
                .padding()
            }
            .defaultScrollAnchor(.bottom)
            .scrollDismissesKeyboard(.interactively)
            .safeAreaInset(edge: .bottom) { bar }
            .navigationTitle("Stoop").navigationBarTitleDisplayMode(.inline)
            .toolbar {
                Menu("More", systemImage: "ellipsis.circle") {
                    Toggle("Speak the answers", systemImage: "speaker.wave.2", isOn: $voice.speaks)
                    Button("Forget This Mac…", systemImage: "xmark.circle", role: .destructive) { asksToForget = true }
                }
            }
            .confirmationDialog("Forget this Mac?", isPresented: $asksToForget, titleVisibility: .visible) {
                Button("Forget", role: .destructive) { conversation.forget() }
            } message: { Text("To use it again you need a new code from the Mac. On the Mac, stoop phone --forget lets no phone in any more.") }
        }
        .onAppear {
            conversation.aloud = { voice.speaks }
            conversation.onVoice = { voice.say($0, $1) }
            voice.onHeard = { conversation.ask($0) }
        }
        .onChange(of: chosen) {
            guard let c = chosen else { return }
            chosen = nil
            Task {
                conversation.picture = (try? await c.loadTransferable(type: Data.self)).flatMap(Picture.ready)
                if conversation.picture == nil { conversation.note("This picture could not be read.") }
            }
        }
    }

    private var bar: some View {
        VStack(spacing: 10) {
            if let p = conversation.picture.flatMap(UIImage.init(data:)) {
                HStack(alignment: .top) {
                    Image(uiImage: p).resizable().scaledToFit().frame(height: 90).clipShape(.rect(cornerRadius: 8)).accessibilityLabel("Picture to ask about")
                    Button("Remove the picture", systemImage: "xmark.circle.fill") { conversation.picture = nil }.labelStyle(.iconOnly).foregroundStyle(.secondary)
                    Spacer()
                }
            }
            if let t = voice.trouble { Text(t).font(.footnote).foregroundStyle(.red) }
            if voice.listening { Text(voice.heard.isEmpty ? "Listening…" : voice.heard).frame(maxWidth: .infinity, alignment: .leading) }
            HStack(alignment: .bottom, spacing: 12) {
                PhotosPicker(selection: $chosen, matching: .images) { Image(systemName: "photo.badge.plus").font(.title2).frame(width: 40, height: 40) }.accessibilityLabel("Add a picture")
                TextField("Ask your Mac", text: $text, axis: .vertical).lineLimit(1...5).focused($typing).padding(.horizontal, 12).padding(.vertical, 9)
                    .background(.fill.tertiary, in: .rect(cornerRadius: 20))
                if text.isEmpty {
                    Button { voice.listening ? voice.finish() : voice.listen() } label: {
                        Image(systemName: voice.listening ? "checkmark" : "mic.fill").font(.title2).frame(width: 44, height: 44).foregroundStyle(.white)
                            .background(voice.listening ? AnyShapeStyle(.red) : AnyShapeStyle(.tint), in: .circle)
                    }
                    .disabled(conversation.working).accessibilityLabel(voice.listening ? "Send what I said" : "Speak")
                } else {
                    Button {
                        voice.stop()
                        conversation.ask(text)
                        (text, typing) = ("", false)
                    } label: { Image(systemName: "arrow.up").font(.title2.bold()).frame(width: 44, height: 44).foregroundStyle(.white).background(.tint, in: .circle) }
                        .disabled(conversation.working).accessibilityLabel("Send")
                }
            }
        }
        .padding(.horizontal).padding(.vertical, 10).background(.bar)
    }
}
