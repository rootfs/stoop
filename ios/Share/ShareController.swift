import SwiftUI
import UIKit
import UniformTypeIdentifiers

/// "Ask Stoop" in the share sheet: a question about the picture, answered there.
@objc(ShareController)
final class ShareController: UIViewController {
    private let conversation = Conversation()

    override func viewDidLoad() {
        super.viewDidLoad()
        let view = UIHostingController(rootView: ShareView(conversation: conversation) { [weak self] in
            self?.conversation.stop()
            self?.extensionContext?.completeRequest(returningItems: nil)
        })
        addChild(view)
        view.view.frame = self.view.bounds
        view.view.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        self.view.addSubview(view.view)
        view.didMove(toParent: self)
        let given = extensionContext?.inputItems.compactMap { $0 as? NSExtensionItem }.flatMap { $0.attachments ?? [] }
        let picture = given?.first { $0.hasItemConformingToTypeIdentifier(UTType.image.identifier) }
        picture?.loadDataRepresentation(forTypeIdentifier: UTType.image.identifier) { [conversation] data, _ in
            let ready = data.flatMap(Picture.ready)
            Task { @MainActor in
                conversation.picture = ready
                if ready == nil { conversation.note("This picture could not be read.") }
            }
        }
    }
}

struct ShareView: View {
    @State var conversation: Conversation
    let close: () -> Void
    @State private var text = ""
    @FocusState private var typing: Bool

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 14) {
                    if let p = conversation.picture.flatMap(UIImage.init(data:)) {
                        Image(uiImage: p).resizable().scaledToFit().frame(maxHeight: 220).clipShape(.rect(cornerRadius: 12))
                    }
                    ForEach(conversation.entries) { EntryView(entry: $0) }
                    if let r = conversation.risk { RiskView(conversation: conversation, risk: r) }
                    if conversation.working { WorkingView(conversation: conversation) }
                }
                .padding()
            }
            .safeAreaInset(edge: .bottom) {
                if Keep.agreed == nil || conversation.mac == nil {
                    Text("Open Stoop first, and connect it to your Mac.").padding()
                } else {
                    HStack {
                        TextField("Ask about this picture", text: $text, axis: .vertical).textFieldStyle(.roundedBorder).focused($typing).onSubmit(ask)
                        Button("Ask", action: ask).buttonStyle(.borderedProminent).disabled(text.isEmpty || conversation.working)
                    }
                    .padding().background(.bar)
                }
            }
            .navigationTitle("Ask Stoop").navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("Done", action: close) }
        }
        .onAppear { typing = true }
    }

    private func ask() {
        conversation.ask(text)
        (text, typing) = ("", false)
    }
}
