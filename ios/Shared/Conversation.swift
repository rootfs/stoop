import LocalAuthentication
import SwiftUI
import UserNotifications

struct Entry: Identifiable, Equatable {
    enum Who { case you, stoop, note }
    let id = UUID()
    var who: Who
    var text: String
    var picture: Data?
}

/// One conversation with the Mac, for the app and the share sheet.
@MainActor @Observable
final class Conversation {
    struct Risk: Equatable { var id: Int; var what: String }

    private(set) var entries: [Entry] = []
    private(set) var working = false
    private(set) var doing: String?
    private(set) var risk: Risk?
    var picture: Data?
    var mac: Mac? = Keep.mac()
    /// Whether the answers are wanted aloud, and who says them.
    var aloud: () -> Bool = { false }
    var onVoice: (String, Data?) -> Void = { _, _ in }
    /// Otherwise what waits to be allowed is told in a notification.
    var inFront = true
    private var turn: Task<Void, Never>?
    private var number = 0

    func note(_ text: String) { entries.append(Entry(who: .note, text: text)) }

    func ask(_ text: String) {
        let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, !working else { return }
        guard let mac else { return note(Trouble.notPaired.localizedDescription) }
        entries.append(Entry(who: .you, text: text, picture: picture))
        let sent = picture
        (picture, working, doing) = (nil, true, nil)
        // The last answer may still be spoken.
        turn?.cancel()
        number += 1
        turn = Task { [number] in
            var why: String?
            do {
                for try await t in Line.ask(mac, text, picture: sent, aloud: aloud()) where number == self.number { hear(t) }
            } catch {
                why = Task.isCancelled ? nil : error.localizedDescription
            }
            guard number == self.number, working else { return }
            end(why ?? "Stopped.")
        }
    }

    func stop() { turn?.cancel() }

    /// To allow it they have to come here: a notification can be tapped by anyone.
    private func notify(_ id: Int, _ what: String) {
        let c = UNMutableNotificationContent()
        (c.title, c.body, c.sound) = ("Allow this on your Mac?", what, .default)
        UNUserNotificationCenter.current().add(UNNotificationRequest(identifier: "\(id)", content: c, trigger: nil))
    }

    private func end(_ why: String?) {
        if let why { note(why) }
        (working, doing, risk) = (false, nil, nil)
    }

    private func hear(_ t: Told) {
        switch t {
        case .said(let s):
            if entries.last?.who == .stoop { entries[entries.count - 1].text += " " + s } else { entries.append(Entry(who: .stoop, text: s)) }
        case .voice(let s, let sound): onVoice(s, sound)
        case .doing(let d): doing = d
        case .blocked(let why): note("Blocked: \(why)")
        case .allow(let id, let what):
            risk = Risk(id: id, what: what)
            if !inFront { notify(id, what) }
        case .settled(let id):
            if risk?.id == id { risk = nil }
            UNUserNotificationCenter.current().removeDeliveredNotifications(withIdentifiers: ["\(id)"])
        case .stopped(let why): end(why)
        case .done: end(nil)
        }
    }

    /// Answers what the Mac waits for. Who allows it has to be the owner of
    /// this phone, not just someone who holds it.
    func answer(_ r: Risk, allow: Bool) async {
        guard let mac, risk == r else { return }
        if allow {
            let owner = LAContext()
            if owner.canEvaluatePolicy(.deviceOwnerAuthentication, error: nil),
               (try? await owner.evaluatePolicy(.deviceOwnerAuthentication, localizedReason: r.what)) != true { return }
        }
        if risk == r { risk = nil }
        do { try await Line.answer(mac, id: r.id, allow: allow) } catch { note(error.localizedDescription) }
    }

    func pair(_ i: Invitation) async throws {
        let m = try await Line.pair(i, name: UIDevice.current.name)
        guard Keep.set(m) else { throw Trouble.refused("This iPhone could not keep the key.") }
        mac = m
    }

    func forget() {
        stop()
        Keep.set(nil)
        mac = nil
        (entries, picture) = ([], nil)
    }
}

/// What was asked and answered.
struct EntryView: View {
    let entry: Entry

    var body: some View {
        switch entry.who {
        case .note:
            Text(entry.text).font(.footnote).foregroundStyle(.secondary).frame(maxWidth: .infinity)
        default:
            let you = entry.who == .you
            VStack(alignment: you ? .trailing : .leading, spacing: 6) {
                if let p = entry.picture.flatMap(UIImage.init(data:)) {
                    Image(uiImage: p).resizable().scaledToFit().clipShape(.rect(cornerRadius: 12)).frame(maxWidth: .infinity, maxHeight: 160, alignment: .trailing).accessibilityLabel("The picture you sent")
                }
                Text(entry.text).textSelection(.enabled).padding(.horizontal, 14).padding(.vertical, 10)
                    .foregroundStyle(you ? .white : .primary)
                    .background(you ? AnyShapeStyle(.tint) : AnyShapeStyle(.fill.secondary), in: .rect(cornerRadius: 18))
            }
            .frame(maxWidth: .infinity, alignment: you ? .trailing : .leading)
            .padding(you ? .leading : .trailing, 44)
        }
    }
}

/// What the Mac waits for.
struct RiskView: View {
    let conversation: Conversation
    let risk: Conversation.Risk

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label("Allow this on your Mac?", systemImage: "hand.raised.fill").font(.headline)
            ScrollView { Text(risk.what).frame(maxWidth: .infinity, alignment: .leading) }.frame(maxHeight: 140).fixedSize(horizontal: false, vertical: true)
            HStack {
                Button("Don’t Allow", role: .cancel) { Task { await conversation.answer(risk, allow: false) } }.buttonStyle(.bordered)
                Spacer()
                Button("Allow") { Task { await conversation.answer(risk, allow: true) } }.buttonStyle(.borderedProminent)
            }
        }
        .padding().background(.orange.opacity(0.15), in: .rect(cornerRadius: 18))
    }
}

struct WorkingView: View {
    let conversation: Conversation

    var body: some View {
        HStack(spacing: 10) {
            ProgressView()
            Text(conversation.doing ?? "Your Mac is on it…").font(.footnote).foregroundStyle(.secondary).lineLimit(2)
            Spacer()
            Button("Stop", role: .destructive) { conversation.stop() }.font(.footnote.bold())
        }
    }
}
