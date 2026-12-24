import Foundation
import SwiftUI

enum Notice {
    /// The same text as on the Mac.
    static let text = Bundle(for: Line.self).url(forResource: "DISCLAIMER", withExtension: "md").flatMap { try? String(contentsOf: $0, encoding: .utf8) } ?? ""

    static var paragraphs: [AttributedString] {
        text.components(separatedBy: "\n").dropFirst().reduce(into: [""]) { all, l in
            if l.isEmpty || l.hasPrefix("#") || l.hasPrefix("- ") { all.append("") }
            all[all.count - 1] += (all[all.count - 1].isEmpty ? "" : " ") + l
            if l.hasPrefix("#") { all.append("") }
        }
        .filter { !$0.isEmpty }
        .map { p in
            let heading = p.hasPrefix("#")
            let plain = p.replacingOccurrences(of: "](LICENSE)", with: "](https://github.com/rootfs/stoop/blob/main/LICENSE)")
            let shown = heading ? String(plain.drop { $0 == "#" || $0 == " " }) : plain.hasPrefix("- ") ? "•  " + plain.dropFirst(2) : plain
            var a = (try? AttributedString(markdown: shown, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))) ?? AttributedString(shown)
            if heading { a.font = .headline }
            return a
        }
    }
}
