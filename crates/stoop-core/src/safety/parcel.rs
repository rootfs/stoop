//! Parcel numbers. A detector of personal data takes them for account
//! numbers, but they are made to be typed into a carrier's site and open
//! nothing. Only formats with a check digit count, so that an account number
//! hardly ever passes for one.

/// Whether all of `text` is one parcel number: UPS (`1Z…`) or the
/// international postal format (UPU S10, such as `RR473124829GB`).
pub(super) fn is_parcel_number(text: &str) -> bool {
    let c: Vec<char> = text.trim().chars().filter(|c| !matches!(c, ' ' | '-')).map(|c| c.to_ascii_uppercase()).collect();
    ups(&c) || postal(&c)
}

fn ups(c: &[char]) -> bool {
    let Some((&check, body)) = c.strip_prefix(&['1', 'Z']).filter(|r| r.len() == 16).and_then(<[char]>::split_last) else {
        return false;
    };
    let mut sum = 0;
    for (i, c) in body.iter().enumerate() {
        let value = match c {
            '0'..='9' => *c as u32 - '0' as u32,
            'A'..='Z' => (*c as u32 - 63) % 10,
            _ => return false,
        };
        sum += value * if i % 2 == 1 { 2 } else { 1 };
    }
    check.to_digit(10) == Some((10 - sum % 10) % 10)
}

fn postal(c: &[char]) -> bool {
    if c.len() != 13 || !c[..2].iter().chain(&c[11..]).all(char::is_ascii_uppercase) {
        return false;
    }
    let Some(digits) = c[2..11].iter().map(|c| c.to_digit(10)).collect::<Option<Vec<u32>>>() else { return false };
    let sum: u32 = digits.iter().zip([8, 6, 4, 2, 3, 5, 9, 7]).map(|(d, w)| d * w).sum();
    let check = match 11 - sum % 11 {
        10 => 0,
        11 => 5,
        n => n,
    };
    digits[8] == check
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_whole_numbers_with_the_right_check_digit_are_parcels() {
        for yes in ["1Z999AA10123456784", "1Z 999 AA1 01 2345 6784", "1z5r89390357567127", "RR473124829GB", "rr 473 124 829 gb"] {
            assert!(is_parcel_number(yes), "{yes}");
        }
        for no in [
            "1Z999AA10123456785",
            "RR473124828GB",
            "RR473124829G1",
            "1Z999AA10123456784 and 4111111111111111",
            "DE44500105175407324931",
            "4111111111111111",
            "123-45-6789",
            "",
        ] {
            assert!(!is_parcel_number(no), "{no}");
        }
    }
}
