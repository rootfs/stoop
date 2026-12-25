// Draws windows with real AppKit controls and without showing them, for the
// test of clicks on what an app does not describe.
//   swift draw_windows.swift WINDOWS.json FOLDER
// Writes FOLDER/N.png at two pixels a point, and prints where the two controls
// of each window are, in points from the top left.
import AppKit

struct Control: Codable { let role, label, symbol: String }
struct Window: Codable { let title: String; let words: [String]; let controls: [Control]; let icons: Bool }

let size = NSSize(width: 640, height: 400)
_ = NSApplication.shared
let windows = try JSONDecoder().decode([Window].self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1])))
var places: [[[Double]]] = []

func text(_ s: String, _ size: CGFloat, _ weight: NSFont.Weight = .regular) -> NSTextField {
    let t = NSTextField(labelWithString: s)
    t.font = .systemFont(ofSize: size, weight: weight)
    t.textColor = .black
    t.sizeToFit()
    return t
}

for (n, w) in windows.enumerated() {
    let page = NSView(frame: NSRect(origin: .zero, size: size))
    page.appearance = NSAppearance(named: .aqua)
    let holder = NSWindow(contentRect: page.frame, styleMask: [.borderless], backing: .buffered, defer: false)
    holder.contentView = page
    var top: CGFloat = 16
    func put(_ v: NSView, _ x: CGFloat) {
        v.setFrameOrigin(NSPoint(x: x, y: size.height - top - v.frame.height))
        page.addSubview(v)
    }
    put(text(w.title, 13, .semibold), 260)
    top = 60
    let menu = !w.icons && w.controls[0].role == "menu_item"
    var x: CGFloat = 230
    var at: [[Double]] = []
    for c in w.controls {
        let v: NSView
        if w.icons {
            let b = NSButton(image: NSImage(systemSymbolName: c.symbol, accessibilityDescription: nil)!, target: nil, action: nil)
            b.bezelStyle = .texturedRounded
            b.setFrameSize(NSSize(width: 38, height: 26))
            v = b
        } else if menu {
            v = text(c.label, 13)
        } else {
            let b = NSButton(title: c.label, target: nil, action: nil)
            b.bezelStyle = .rounded
            b.sizeToFit()
            v = b
        }
        put(v, x)
        at.append([Double(v.frame.minX), Double(top), Double(v.frame.width), Double(v.frame.height)])
        if menu { top += 24 } else { x += v.frame.width + 10 }
    }
    places.append(at)
    top = 180
    for line in w.words {
        put(text(line, 13), 60)
        top += 26
    }
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(size.width) * 2, pixelsHigh: Int(size.height) * 2, bitsPerSample: 8, samplesPerPixel: 4,
                               hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    rep.size = size
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    NSColor(white: 0.96, alpha: 1).setFill()
    page.bounds.fill()
    NSGraphicsContext.restoreGraphicsState()
    page.cacheDisplay(in: page.bounds, to: rep)
    try rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: "\(CommandLine.arguments[2])/\(n).png"))
}
print(String(data: try JSONEncoder().encode(places), encoding: .utf8)!)
