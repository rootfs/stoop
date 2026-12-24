import Foundation
import Security

/// Keeps the Mac's key where the app and its share sheet find it, on this
/// phone only and only while it is unlocked.
enum Keep {
    private static var query: [CFString: Any] {
        var q: [CFString: Any] = [kSecClass: kSecClassGenericPassword, kSecAttrService: "app.stoop", kSecAttrAccount: "mac"]
        if let group = Bundle.main.object(forInfoDictionaryKey: "StoopGroup") as? String { q[kSecAttrAccessGroup] = group }
        return q
    }

    static func mac() -> Mac? {
        var q = query
        q[kSecReturnData] = true
        var found: CFTypeRef?
        guard SecItemCopyMatching(q as CFDictionary, &found) == errSecSuccess, let d = found as? Data else { return nil }
        return try? JSONDecoder().decode(Mac.self, from: d)
    }

    @discardableResult
    static func set(_ mac: Mac?) -> Bool {
        SecItemDelete(query as CFDictionary)
        guard let mac, let d = try? JSONEncoder().encode(mac) else { return mac == nil }
        var q = query
        q[kSecValueData] = d
        q[kSecAttrAccessible] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
        return SecItemAdd(q as CFDictionary, nil) == errSecSuccess
    }

    /// The notice they agreed to. Another wording has to be agreed to again.
    static var agreed: String? {
        get { UserDefaults(suiteName: Bundle.main.object(forInfoDictionaryKey: "StoopGroup") as? String)?.string(forKey: "agreed") }
        set { UserDefaults(suiteName: Bundle.main.object(forInfoDictionaryKey: "StoopGroup") as? String)?.set(newValue, forKey: "agreed") }
    }
}
