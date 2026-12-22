//! Reuse the Google OAuth token written by Agy Open Astra.
//!
//! pi reads the same credential file in place. It does not copy the refresh token
//! into ~/.pi/agent/auth.json and logout from pi does not delete the shared file.

use std::path::PathBuf;
use std::sync::LazyLock;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Map, Value, json};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

use crate::auth::{
    AuthError, AuthEvent, AuthInteraction, AuthResult, LoginOptions, ModelAuth, OAuthAuth, OAuthCredential,
};
use crate::types::now_ms;

const TOKEN_URL: &str = "https://oauth2.googleapis.com/token";
const REFRESH_TIMEOUT: Duration = Duration::from_secs(20);
// Match Gemma-Lite: use the current access token until it has less than one minute left.
const MIN_TOKEN_LIFETIME_MS: i64 = 60 * 1000;

static REFRESH_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

#[derive(Default)]
pub struct AntigravityNativeOAuth;

#[async_trait]
impl OAuthAuth for AntigravityNativeOAuth {
    fn name(&self) -> &str {
        "Google Antigravity (native)"
    }

    fn is_subscription(&self) -> bool {
        true
    }

    fn login_label(&self) -> Option<&str> {
        Some("Use existing Agy Open Astra Google login")
    }

    async fn login(
        &self,
        interaction: &dyn AuthInteraction,
        _options: &LoginOptions,
        cancel: CancellationToken,
    ) -> AuthResult<OAuthCredential> {
        if cancel.is_cancelled() {
            return Err(AuthError::Cancelled);
        }
        let path = token_path()?;
        let credential = read_external_credential()?.ok_or_else(|| {
            AuthError::other(format!(
                "No Agy Open Astra Google token found at {}. Sign in with Agy Open Astra first.",
                path.display()
            ))
        })?;
        interaction.notify(AuthEvent::Progress {
            message: "Using the existing Agy Open Astra Google credential; no second sign-in is needed.".into(),
        });
        Ok(credential)
    }

    async fn external_credential(&self) -> AuthResult<Option<OAuthCredential>> {
        read_external_credential()
    }

    async fn refresh(&self, credential: &OAuthCredential, cancel: CancellationToken) -> AuthResult<OAuthCredential> {
        let _guard = REFRESH_LOCK.lock().await;
        if cancel.is_cancelled() {
            return Err(AuthError::Cancelled);
        }

        let path = token_path()?;
        let mut document = match std::fs::read_to_string(&path) {
            Ok(raw) => serde_json::from_str::<Value>(&raw)
                .map_err(|error| AuthError::other(format!("Invalid Agy OAuth token file: {error}")))?,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(AuthError::other(format!("Agy OAuth token file not found: {}", path.display())));
            }
            Err(error) => {
                return Err(AuthError::other(format!("Read Agy OAuth token file: {error}")));
            }
        };

        let current = credential_from_document(&document)?;
        if !current.expires_within(now_ms(), MIN_TOKEN_LIFETIME_MS) {
            return Ok(current);
        }

        let refresh_token =
            if current.refresh.is_empty() { credential.refresh.as_str() } else { current.refresh.as_str() };
        if refresh_token.is_empty() {
            return Err(AuthError::other(
                "The Agy Google credential has expired and contains no refresh token. Sign in again with Agy Open Astra.",
            ));
        }

        let client_id = env_or("AGY_GOOGLE_CLIENT_ID", embedded_client_id());
        let client_secret = env_or("AGY_GOOGLE_CLIENT_SECRET", embedded_client_secret());
        if client_id.is_empty() || client_secret.is_empty() {
            return Err(AuthError::other("Google Antigravity OAuth client credentials are unavailable."));
        }

        let request = crate::registry::http_client().post(TOKEN_URL).form(&[
            ("refresh_token", refresh_token),
            ("client_id", client_id.as_str()),
            ("client_secret", client_secret.as_str()),
            ("grant_type", "refresh_token"),
        ]);
        let response = tokio::select! {
            _ = cancel.cancelled() => return Err(AuthError::Cancelled),
            result = tokio::time::timeout(REFRESH_TIMEOUT, request.send()) => {
                match result {
                    Ok(Ok(response)) => response,
                    Ok(Err(error)) => return Err(AuthError::Http(format!("Google OAuth refresh failed: {error}"))),
                    Err(_) => return Err(AuthError::other("Google OAuth refresh timed out.")),
                }
            }
        };
        let status = response.status();
        let raw = response
            .text()
            .await
            .map_err(|error| AuthError::Http(format!("Read Google OAuth refresh response: {error}")))?;
        let refreshed: Value = serde_json::from_str(&raw)
            .map_err(|error| AuthError::other(format!("Decode Google OAuth refresh response: {error}")))?;
        if !status.is_success() || refreshed["access_token"].as_str().is_none_or(str::is_empty) {
            let detail = refreshed["error_description"]
                .as_str()
                .or_else(|| refreshed["error"].as_str())
                .unwrap_or(status.canonical_reason().unwrap_or("unknown error"));
            return Err(AuthError::other(format!("Google OAuth refresh returned {status}: {detail}")));
        }

        let access = refreshed["access_token"].as_str().unwrap_or_default().to_string();
        let new_refresh =
            refreshed["refresh_token"].as_str().filter(|value| !value.is_empty()).unwrap_or(refresh_token).to_string();
        let token_type = refreshed["token_type"].as_str().unwrap_or("Bearer").to_string();
        let expires_in = refreshed["expires_in"].as_i64().unwrap_or(3600);
        if expires_in <= 0 {
            return Err(AuthError::other("Google OAuth refresh returned an invalid expires_in value."));
        }
        let expiry = now_ms().saturating_add(expires_in.saturating_mul(1000));

        let token_object = document
            .get_mut("token")
            .and_then(Value::as_object_mut)
            .ok_or_else(|| AuthError::other("Agy OAuth token file has no token object."))?;
        token_object.insert("access_token".into(), json!(access));
        token_object.insert("refresh_token".into(), json!(new_refresh));
        token_object.insert("token_type".into(), json!(token_type));
        token_object.insert("expiry".into(), json!(format_rfc3339_utc(expiry)));
        write_token_document(&path, &document)?;

        credential_from_document(&document)
    }

    fn to_auth(&self, credential: &OAuthCredential) -> ModelAuth {
        ModelAuth { api_key: Some(credential.access.clone()), ..ModelAuth::default() }
    }
}

/// The live access token written by Agy Open Astra, refreshed in that file when necessary.
pub(crate) async fn current_external_access_token(
    cancel: CancellationToken,
) -> AuthResult<Option<String>> {
    let Some(credential) = read_external_credential()? else {
        return Ok(None);
    };
    let credential = AntigravityNativeOAuth.refresh(&credential, cancel).await?;
    Ok(Some(credential.access))
}

/// OAuth account kind stored by Agy ("consumer" or an enterprise auth method).
pub(crate) fn external_auth_method() -> Option<String> {
    read_external_credential()
        .ok()
        .flatten()
        .and_then(|credential| {
            credential
                .extra
                .get("auth_method")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
}

fn read_external_credential() -> AuthResult<Option<OAuthCredential>> {
    let path = token_path()?;
    let raw = match std::fs::read_to_string(&path) {
        Ok(raw) => raw,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(AuthError::other(format!("Read Agy OAuth token file: {error}"))),
    };
    let document: Value = serde_json::from_str(&raw)
        .map_err(|error| AuthError::other(format!("Invalid Agy OAuth token file: {error}")))?;
    credential_from_document(&document).map(Some)
}

fn credential_from_document(document: &Value) -> AuthResult<OAuthCredential> {
    let token = document
        .get("token")
        .and_then(Value::as_object)
        .ok_or_else(|| AuthError::other("Agy OAuth token file has no token object."))?;
    let access = token.get("access_token").and_then(Value::as_str).unwrap_or_default().to_string();
    let refresh = token.get("refresh_token").and_then(Value::as_str).unwrap_or_default().to_string();
    if access.is_empty() && refresh.is_empty() {
        return Err(AuthError::other("Agy OAuth token file contains neither an access token nor a refresh token."));
    }
    let expires = token.get("expiry").and_then(Value::as_str).and_then(parse_rfc3339_ms).unwrap_or(0);
    let mut extra = Map::new();
    for field in ["auth_method", "email"] {
        if let Some(value) = document.get(field) {
            extra.insert(field.to_string(), value.clone());
        }
    }
    if let Some(token_type) = token.get("token_type") {
        extra.insert("token_type".into(), token_type.clone());
    }
    Ok(OAuthCredential { refresh, access, expires, extra })
}

fn token_path() -> AuthResult<PathBuf> {
    if let Some(override_path) = std::env::var_os("PI_AGY_ANTIGRAVITY_TOKEN_PATH") {
        if !override_path.is_empty() {
            return Ok(PathBuf::from(override_path));
        }
    }

    #[cfg(windows)]
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"));
    #[cfg(not(windows))]
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"));

    let home =
        home.ok_or_else(|| AuthError::other("Cannot locate the home directory for the Agy Google credential."))?;
    Ok(PathBuf::from(home).join(".gemini").join("antigravity-cli").join("antigravity-oauth-token"))
}

fn write_token_document(path: &std::path::Path, document: &Value) -> AuthResult<()> {
    let parent = path.parent().ok_or_else(|| AuthError::other("Agy OAuth token path has no parent directory."))?;
    std::fs::create_dir_all(parent)
        .map_err(|error| AuthError::other(format!("Create Agy OAuth token directory: {error}")))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700))
            .map_err(|error| AuthError::other(format!("Protect Agy OAuth token directory: {error}")))?;
    }
    let encoded = serde_json::to_vec_pretty(document)
        .map_err(|error| AuthError::other(format!("Encode Agy OAuth token file: {error}")))?;
    std::fs::write(path, encoded).map_err(|error| AuthError::other(format!("Write Agy OAuth token file: {error}")))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
            .map_err(|error| AuthError::other(format!("Protect Agy OAuth token file: {error}")))?;
    }
    Ok(())
}

fn env_or(name: &str, fallback: String) -> String {
    std::env::var(name).ok().filter(|value| !value.trim().is_empty()).unwrap_or(fallback)
}

fn embedded_client_id() -> String {
    String::from_utf8_lossy(&[
        49, 48, 55, 49, 48, 48, 54, 48, 54, 48, 53, 57, 49, 45, 116, 109, 104, 115, 115, 105, 110, 50, 104, 50, 49,
        108, 99, 114, 101, 50, 51, 53, 118, 116, 111, 108, 111, 106, 104, 52, 103, 52, 48, 51, 101, 112, 46, 97, 112,
        112, 115, 46, 103, 111, 111, 103, 108, 101, 117, 115, 101, 114, 99, 111, 110, 116, 101, 110, 116, 46, 99, 111,
        109,
    ])
    .into_owned()
}

fn embedded_client_secret() -> String {
    String::from_utf8_lossy(&[
        71, 79, 67, 83, 80, 88, 45, 75, 53, 56, 70, 87, 82, 52, 56, 54, 76, 100, 76, 74, 49, 109, 76, 66, 56, 115, 88,
        67, 52, 122, 54, 113, 68, 65, 102,
    ])
    .into_owned()
}

/// Parse an RFC 3339 timestamp into Unix milliseconds without another date-time dependency.
fn parse_rfc3339_ms(value: &str) -> Option<i64> {
    let bytes = value.as_bytes();
    if bytes.len() < 20
        || bytes.get(4) != Some(&b'-')
        || bytes.get(7) != Some(&b'-')
        || !(bytes.get(10) == Some(&b'T') || bytes.get(10) == Some(&b't'))
        || bytes.get(13) != Some(&b':')
        || bytes.get(16) != Some(&b':')
    {
        return None;
    }
    let number = |start: usize, end: usize| -> Option<i64> { value.get(start..end)?.parse::<i64>().ok() };
    let year = number(0, 4)?;
    let month = number(5, 7)?;
    let day = number(8, 10)?;
    let hour = number(11, 13)?;
    let minute = number(14, 16)?;
    let second = number(17, 19)?;
    if !(1..=12).contains(&month)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&minute)
        || !(0..=59).contains(&second)
    {
        return None;
    }
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        _ => return None,
    };
    if !(1..=max_day).contains(&day) {
        return None;
    }

    let mut index = 19;
    let mut millis = 0i64;
    if bytes.get(index) == Some(&b'.') {
        index += 1;
        let start = index;
        while bytes.get(index).is_some_and(|byte| byte.is_ascii_digit()) {
            index += 1;
        }
        if index == start {
            return None;
        }
        let fraction = value.get(start..index)?;
        let mut digits = fraction.chars().take(3).collect::<String>();
        while digits.len() < 3 {
            digits.push('0');
        }
        millis = digits.parse::<i64>().ok()?;
    }

    let offset_seconds =
        if index + 1 == bytes.len() && (bytes.get(index) == Some(&b'Z') || bytes.get(index) == Some(&b'z')) {
            0
        } else if index + 6 == bytes.len()
            && (bytes.get(index) == Some(&b'+') || bytes.get(index) == Some(&b'-'))
            && bytes.get(index + 3) == Some(&b':')
        {
            let hours = value.get(index + 1..index + 3)?.parse::<i64>().ok()?;
            let minutes = value.get(index + 4..index + 6)?.parse::<i64>().ok()?;
            if hours > 23 || minutes > 59 {
                return None;
            }
            let magnitude = (hours * 60 + minutes) * 60;
            if bytes[index] == b'+' { magnitude } else { -magnitude }
        } else {
            return None;
        };
    let days = days_from_civil(year, month, day);
    let local_seconds = days.checked_mul(86_400)?.checked_add(hour * 3600 + minute * 60 + second)?;
    local_seconds.checked_sub(offset_seconds)?.checked_mul(1000)?.checked_add(millis)
}

fn format_rfc3339_utc(timestamp_ms: i64) -> String {
    let seconds = timestamp_ms.div_euclid(1000);
    let millis = timestamp_ms.rem_euclid(1000);
    let days = seconds.div_euclid(86_400);
    let day_seconds = seconds.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let hour = day_seconds / 3600;
    let minute = (day_seconds % 3600) / 60;
    let second = day_seconds % 60;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let adjusted_year = year - if month <= 2 { 1 } else { 0 };
    let era = adjusted_year.div_euclid(400);
    let year_of_era = adjusted_year - era * 400;
    let month_prime = month + if month > 2 { -3 } else { 9 };
    let day_of_year = (153 * month_prime + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

fn civil_from_days(days_since_epoch: i64) -> (i64, i64, i64) {
    let z = days_since_epoch + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z - era * 146_097;
    let year_of_era = (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let mut year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_prime + 2) / 5 + 1;
    let month = month_prime + if month_prime < 10 { 3 } else { -9 };
    year += if month <= 2 { 1 } else { 0 };
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_agy_open_astra_token_file_shape() {
        let document = serde_json::json!({
            "auth_method": "consumer",
            "email": "user@example.invalid",
            "token": {
                "access_token": "test-access-token",
                "refresh_token": "test-refresh-token",
                "token_type": "Bearer",
                "expiry": "2026-12-21T12:34:56.123Z"
            }
        });

        let credential = credential_from_document(&document).unwrap();
        assert_eq!(credential.access, "test-access-token");
        assert_eq!(credential.refresh, "test-refresh-token");
        assert_eq!(credential.expires, parse_rfc3339_ms("2026-12-21T12:34:56.123Z").unwrap());
        assert_eq!(credential.extra["auth_method"], "consumer");
        assert_eq!(credential.extra["email"], "user@example.invalid");
        assert_eq!(credential.extra["token_type"], "Bearer");
    }

    #[test]
    fn rejects_an_agy_token_file_without_either_token() {
        let document = serde_json::json!({
            "token": { "access_token": "", "refresh_token": "" }
        });
        assert!(credential_from_document(&document).is_err());
    }

    #[test]
    fn rfc3339_timestamp_parser_handles_offsets_and_fractional_seconds() {
        let utc = parse_rfc3339_ms("2026-12-21T12:34:56.123Z").unwrap();
        let offset = parse_rfc3339_ms("2026-12-21T14:34:56.123+02:00").unwrap();
        assert_eq!(utc, offset);
        assert_eq!(parse_rfc3339_ms(&format_rfc3339_utc(utc)), Some(utc));
    }

    #[test]
    fn rfc3339_timestamp_parser_rejects_invalid_dates() {
        assert_eq!(parse_rfc3339_ms("2026-02-30T12:00:00Z"), None);
        assert_eq!(parse_rfc3339_ms("not-a-date"), None);
    }
}
