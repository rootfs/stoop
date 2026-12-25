import ImageIO
import UIKit
import XCTest

final class Tests: XCTestCase {
    private let cert = String(repeating: "ab", count: 32)

    func testAnInvitationIsReadAndAnythingElseIsNot() throws {
        let i = try XCTUnwrap(Invitation(XCTUnwrap(URL(string: "stoop://pair?hosts=Studio.local,10.0.0.5&port=47813&cert=\(cert)&code=a-_9"))))
        XCTAssertEqual(i.hosts, ["Studio.local", "10.0.0.5"])
        XCTAssertEqual([String(i.port), i.certificate, i.code], ["47813", cert, "a-_9"])
        for bad in [
            "https://pair?hosts=a&port=1&cert=\(cert)&code=x", "stoop://other?hosts=a&port=1&cert=\(cert)&code=x",
            "stoop://pair?hosts=&port=1&cert=\(cert)&code=x", "stoop://pair?hosts=a&port=70000&cert=\(cert)&code=x",
            "stoop://pair?hosts=a&port=1&cert=abc&code=x", "stoop://pair?hosts=a&port=1&cert=\(cert)&code=",
            "stoop://pair?hosts=a%2Fb@c&port=1&cert=\(cert)&code=x",
        ] { XCTAssertNil(URL(string: bad).flatMap(Invitation.init), bad) }
    }

    func testWhatTheMacTells() {
        XCTAssertEqual(Told(line: #"{"said":"Hi"}"#), .said("Hi"))
        XCTAssertEqual(Told(line: #"{"allow":{"id":3,"what":"send it","seconds":60}}"#), .allow(id: 3, what: "send it"))
        XCTAssertEqual(Told(line: #"{"end":"stopped","why":"You did not allow it."}"#), .stopped("You did not allow it."))
        XCTAssertEqual(Told(line: #"{"end":"done"}"#), .done)
        XCTAssertEqual(Told(line: #"{"voice":{"text":"Hi","wav":"AAE="}}"#), .voice("Hi", Data([0, 1])))
        XCTAssertEqual(Told(line: #"{"voice":{"text":"Hi","wav":null}}"#), .voice("Hi", nil))
        XCTAssertNil(Told(line: "{}"))
        XCTAssertNil(Told(line: "<html>"))
    }

    func testAPictureIsMadeSmallerUprightAndLosesItsNotes() throws {
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        let image = UIGraphicsImageRenderer(size: CGSize(width: 4000, height: 1000), format: format).image { UIColor.red.setFill(); $0.fill(CGRect(x: 0, y: 0, width: 4000, height: 1000)) }
        let file = NSMutableData()
        let to = try XCTUnwrap(CGImageDestinationCreateWithData(file, "public.jpeg" as CFString, 1, nil))
        let gps = [kCGImagePropertyGPSLatitude: 52.5, kCGImagePropertyGPSLatitudeRef: "N"] as [CFString: Any]
        CGImageDestinationAddImage(to, try XCTUnwrap(image.cgImage), [kCGImagePropertyOrientation: 6, kCGImagePropertyGPSDictionary: gps] as CFDictionary)
        XCTAssertTrue(CGImageDestinationFinalize(to))
        func notes(_ d: Data) -> [CFString: Any] { CGImageSourceCreateWithData(d as CFData, nil).flatMap { CGImageSourceCopyPropertiesAtIndex($0, 0, nil) as? [CFString: Any] } ?? [:] }
        XCTAssertNotNil(notes(file as Data)[kCGImagePropertyGPSDictionary])
        let ready = try XCTUnwrap(Picture.ready(file as Data))
        let n = notes(ready)
        XCTAssertNil(n[kCGImagePropertyGPSDictionary])
        XCTAssertEqual(n[kCGImagePropertyPixelHeight] as? Int, Picture.side, "turned upright")
        XCTAssertNil(Picture.ready(Data("no picture".utf8)))
    }

    func testTheNoticeIsThereAndReadsWithoutMarks() {
        let all = Notice.paragraphs.map { String($0.characters) }
        XCTAssertGreaterThan(all.count, 15)
        XCTAssertTrue(all[0].hasPrefix("Stoop is a personal research project."))
        XCTAssertFalse(all.contains { $0.contains("**") || $0.contains("](") || $0.hasPrefix("#") })
    }

    /// With a Mac: STOOP_LINK is what `stoop phone --pair` shows, STOOP_PICTURE
    /// a file, STOOP_QUESTION and STOOP_ANSWER what to ask and what has to be in
    /// the answer.
    func testWithTheMac() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let i = env["STOOP_LINK"].flatMap(URL.init(string:)).flatMap(Invitation.init) else { throw XCTSkip("no Mac") }
        func trouble(_ work: () async throws -> Void) async -> Trouble? {
            do { try await work(); return nil } catch { return error as? Trouble }
        }
        // Someone in between shows another certificate, and hears nothing.
        var other = i
        other.certificate = cert
        let between = await trouble { _ = try await Line.pair(other, name: "Test") }
        XCTAssertEqual(between, .unreachable)

        let mac = try await Line.pair(i, name: "Test")
        let twice = await trouble { _ = try await Line.pair(i, name: "Test") }
        XCTAssertEqual(twice, .refused("This code is not good any more. Get a new one on the Mac."))
        var stranger = mac
        stranger.key = "guess"
        let unknown = await trouble { for try await _ in Line.ask(stranger, "Hi", picture: nil) {} }
        XCTAssertEqual(unknown, .forgotten)

        let picture = try env["STOOP_PICTURE"].map { try XCTUnwrap(Picture.ready(Data(contentsOf: URL(filePath: $0)))) }
        var said: [String] = [], end: Told?
        let start = Date()
        var sound = 0
        for try await t in Line.ask(mac, env["STOOP_QUESTION"] ?? "What is 17 times 23?", picture: picture, aloud: true) {
            switch t {
            case .said(let s): said.append(s)
            case .voice(_, let d): sound += d?.count ?? 0
            case .done, .stopped:
                end = t
                print("done after \(Date().timeIntervalSince(start)) s")
            default: break
            }
        }
        XCTAssertGreaterThan(sound, 50_000, "the Mac says it")
        print("answered in \(Date().timeIntervalSince(start)) s: \(said.joined(separator: " "))")
        XCTAssertEqual(end, .done)
        XCTAssertTrue(said.joined(separator: " ").contains(env["STOOP_ANSWER"] ?? "391"), "\(said)")
    }

    /// With the Mac of `cargo test a_door_to_try_the_app_on -- --ignored`.
    func testTheMacWaitsForATap() async throws {
        guard let i = ProcessInfo.processInfo.environment["STOOP_TRY"].flatMap(URL.init(string:)).flatMap(Invitation.init) else { throw XCTSkip("no Mac") }
        let mac = try await Line.pair(i, name: "Test")
        for (allow, end) in [(true, Told.done), (false, .stopped("You did not allow it."))] {
            var told: [Told] = []
            for try await t in Line.ask(mac, "send", picture: nil) {
                told.append(t)
                if case .allow(let id, let what) = t {
                    XCTAssertEqual(what, "send the mail")
                    try await Line.answer(mac, id: id, allow: allow)
                }
            }
            XCTAssertEqual(told.last, end)
        }
        // Whoever stops reading stops the Mac, which then takes the next.
        for try await t in Line.ask(mac, "work", picture: nil) { if t == .said("Working.") { break } }
        try await Task.sleep(for: .seconds(1))
        var again: [Told] = []
        for try await t in Line.ask(mac, "hello", picture: nil) { again.append(t) }
        XCTAssertEqual(again, [.said("hello"), .done])
        // It is looked for at all its addresses at once.
        var many = mac
        many.hosts = ["127.0.0.1", "localhost", "127.0.0.1", "localhost"]
        var lost = 0
        for _ in 0..<60 {
            do { for try await _ in Line.ask(many, "hello", picture: nil) {} } catch { lost += 1 }
        }
        XCTAssertEqual(lost, 0)
    }
}
