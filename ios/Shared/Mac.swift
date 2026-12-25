import CryptoKit
import Foundation

/// The user's Mac: where it can be reached, how to tell it from any other, and
/// the key it gave this phone.
struct Mac: Codable, Equatable {
    var hosts: [String]
    var port: Int
    /// SHA-256 of its certificate.
    var certificate: String
    var key: String
}

/// What the square code on the Mac says.
struct Invitation: Equatable {
    var hosts: [String]
    var port: Int
    var certificate: String
    var code: String

    init?(_ url: URL) {
        guard url.scheme == "stoop", url.host() == "pair",
              let items = URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems else { return nil }
        func value(_ name: String) -> String? { items.first { $0.name == name }?.value }
        let ok = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-")
        let hosts = (value("hosts") ?? "").split(separator: ",").map(String.init).filter { $0.unicodeScalars.allSatisfy(ok.contains) }
        guard !hosts.isEmpty, let port = value("port").flatMap(Int.init), (1...65535).contains(port),
              let certificate = value("cert"), certificate.count == 64, certificate.allSatisfy(\.isHexDigit),
              let code = value("code"), !code.isEmpty else { return nil }
        (self.hosts, self.port, self.certificate, self.code) = (hosts, port, certificate.lowercased(), code)
    }
}

/// What the Mac tells while it works.
enum Told: Equatable {
    case said(String)
    /// How that sounds in the Mac's voice, if it could say it.
    case voice(String, Data?)
    case doing(String)
    case blocked(String)
    /// It wants to do this, and waits for a tap.
    case allow(id: Int, what: String)
    case settled(id: Int)
    case done
    case stopped(String)

    /// `nil` for a sign of life, and for what a newer Mac may tell.
    init?(line: String) {
        guard let o = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else { return nil }
        if let t = o["said"] as? String {
            self = .said(t)
        } else if let v = o["voice"] as? [String: Any], let t = v["text"] as? String {
            self = .voice(t, (v["wav"] as? String).flatMap { Data(base64Encoded: $0) })
        } else if let t = o["doing"] as? String {
            self = .doing(t)
        } else if let t = o["blocked"] as? String {
            self = .blocked(t)
        } else if let a = o["allow"] as? [String: Any], let id = a["id"] as? Int, let what = a["what"] as? String {
            self = .allow(id: id, what: what)
        } else if let s = o["settled"] as? [String: Any], let id = s["id"] as? Int {
            self = .settled(id: id)
        } else if let e = o["end"] as? String {
            self = e == "done" ? .done : .stopped(o["why"] as? String ?? "Stopped.")
        } else {
            return nil
        }
    }
}

enum Trouble: LocalizedError, Equatable {
    case notPaired, unreachable, forgotten, refused(String), lost

    var errorDescription: String? {
        switch self {
        case .notPaired: "This iPhone does not know your Mac yet. Open Stoop to connect it."
        case .unreachable: "Your Mac cannot be reached. Is it awake, on the same network, and is “stoop phone” running there?"
        case .forgotten: "Your Mac does not know this iPhone any more. Choose Forget This Mac, and connect it again."
        case .refused(let why): why
        case .lost: "The connection to your Mac was lost, so it stopped."
        }
    }
}

/// Speaks with one Mac and no other: whoever shows another certificate gets
/// nothing, not even the question.
final class Line: NSObject, URLSessionDelegate {
    private let certificate: String
    /// Made at once: several tasks use it from the start.
    private var session = URLSession.shared

    init(certificate: String) {
        self.certificate = certificate
        super.init()
        let c = URLSessionConfiguration.ephemeral
        c.timeoutIntervalForRequest = 15
        c.timeoutIntervalForResource = 3600
        c.waitsForConnectivity = false
        session = URLSession(configuration: c, delegate: self, delegateQueue: nil)
    }

    func close() { session.invalidateAndCancel() }

    func urlSession(_: URLSession, didReceive challenge: URLAuthenticationChallenge) async -> (URLSession.AuthChallengeDisposition, URLCredential?) {
        guard challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
              let trust = challenge.protectionSpace.serverTrust,
              let leaf = (SecTrustCopyCertificateChain(trust) as? [SecCertificate])?.first else { return (.cancelAuthenticationChallenge, nil) }
        let shown = SHA256.hash(data: SecCertificateCopyData(leaf) as Data).map { String(format: "%02x", $0) }.joined()
        return shown == certificate ? (.useCredential, URLCredential(trust: trust)) : (.cancelAuthenticationChallenge, nil)
    }

    private func request(_ host: String, _ port: Int, _ path: String, key: String?, body: [String: Any]?) throws -> URLRequest {
        var c = URLComponents()
        (c.scheme, c.host, c.port, c.path) = ("https", host, port, path)
        guard let url = c.url else { throw Trouble.unreachable }
        var r = URLRequest(url: url)
        if let key { r.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization") }
        if let body {
            r.httpMethod = "POST"
            r.setValue("application/json", forHTTPHeaderField: "Content-Type")
            r.httpBody = try JSONSerialization.data(withJSONObject: body)
        }
        return r
    }

    /// The first of the Mac's addresses that answers as this Mac.
    private func reach(_ hosts: [String], _ port: Int) async throws -> String {
        try await withThrowingTaskGroup(of: String?.self) { group in
            for h in hosts {
                group.addTask {
                    guard var r = try? self.request(h, port, "/v1/hello", key: nil, body: nil) else { return nil }
                    r.timeoutInterval = 6
                    // Without a key it says no, but only this Mac can say it.
                    return (try? await self.session.data(for: r)) == nil ? nil : h
                }
            }
            for try await h in group {
                if let h {
                    group.cancelAll()
                    return h
                }
            }
            throw Trouble.unreachable
        }
    }

    private static func check(_ r: URLResponse, _ why: @autoclosure () -> String) throws {
        switch (r as? HTTPURLResponse)?.statusCode ?? 0 {
        case 200..<300: return
        case 401: throw Trouble.forgotten
        default: throw Trouble.refused(why())
        }
    }

    /// Lets this phone in, and gives what to keep.
    static func pair(_ i: Invitation, name: String) async throws -> Mac {
        let line = Line(certificate: i.certificate)
        defer { line.close() }
        let host = try await line.reach(i.hosts, i.port)
        let (data, r) = try await line.session.data(for: line.request(host, i.port, "/v1/pair", key: nil, body: ["code": i.code, "name": name]))
        try check(r, String(decoding: data, as: UTF8.self))
        guard let key = (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["key"] as? String else { throw Trouble.refused("The Mac gave no key.") }
        return Mac(hosts: i.hosts, port: i.port, certificate: i.certificate, key: key)
    }

    /// Asks the Mac, and tells what comes back as it comes. The Mac stops when
    /// the one who reads this does.
    static func ask(_ mac: Mac, _ text: String, picture: Data?, aloud: Bool = false) -> AsyncThrowingStream<Told, Error> {
        AsyncThrowingStream { out in
            let work = Task {
                let line = Line(certificate: mac.certificate)
                defer { line.close() }
                // What still comes after the end is only how it sounds.
                var ended = false
                do {
                    let host = try await line.reach(mac.hosts, mac.port)
                    var body: [String: Any] = ["text": text, "aloud": aloud]
                    if let picture { body["picture"] = picture.base64EncodedString() }
                    let (bytes, r) = try await line.session.bytes(for: line.request(host, mac.port, "/v1/ask", key: mac.key, body: body))
                    if (r as? HTTPURLResponse)?.statusCode != 200 {
                        var why = ""
                        for try await l in bytes.lines { why += l }
                        try check(r, why)
                    }
                    for try await l in bytes.lines {
                        guard let told = Told(line: l) else { continue }
                        out.yield(told)
                        switch told {
                        case .done, .stopped: ended = true
                        default: break
                        }
                    }
                    if !ended { throw Trouble.lost }
                    out.finish()
                } catch _ where ended {
                    out.finish()
                } catch let e as Trouble {
                    out.finish(throwing: e)
                } catch {
                    out.finish(throwing: Task.isCancelled ? CancellationError() : Trouble.lost)
                }
            }
            out.onTermination = { _ in work.cancel() }
        }
    }

    static func answer(_ mac: Mac, id: Int, allow: Bool) async throws {
        let line = Line(certificate: mac.certificate)
        defer { line.close() }
        let host = try await line.reach(mac.hosts, mac.port)
        let (_, r) = try await line.session.data(for: line.request(host, mac.port, "/v1/allow", key: mac.key, body: ["id": id, "allow": allow]))
        try check(r, "It was too late: the Mac did not do it.")
    }
}
