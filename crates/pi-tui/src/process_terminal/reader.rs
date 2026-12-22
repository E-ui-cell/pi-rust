//! Background threads that read raw stdin and watch for resizes.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::input::Core;
use crate::ui_loop::TerminalSink;

const POLL_INTERVAL: Duration = Duration::from_millis(20);

/// Incremental UTF-8 decoder: holds incomplete sequences across chunks and replaces invalid
/// bytes with U+FFFD, like Node's string decoder.
#[derive(Default)]
pub struct Utf8Decoder {
    pending: Vec<u8>,
}

impl Utf8Decoder {
    pub fn decode(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        let mut rest: &[u8] = &self.pending;
        loop {
            match std::str::from_utf8(rest) {
                Ok(text) => {
                    out.push_str(text);
                    rest = &[];
                    break;
                }
                Err(error) => {
                    let valid = error.valid_up_to();
                    out.push_str(std::str::from_utf8(&rest[..valid]).unwrap_or_default());
                    match error.error_len() {
                        Some(len) => {
                            out.push('\u{FFFD}');
                            rest = &rest[valid + len..];
                        }
                        None => {
                            rest = &rest[valid..];
                            break;
                        }
                    }
                }
            }
        }
        self.pending = rest.to_vec();
        out
    }
}

/// A running input thread. Dropping it does not stop the thread; call [`ReaderThread::stop`].
pub struct ReaderThread {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl ReaderThread {
    pub fn stop(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn wait_timeout(core: &Arc<Mutex<Core>>) -> Duration {
    let deadline = core.lock().ok().and_then(|core| core.next_deadline());
    match deadline {
        Some(deadline) => deadline.saturating_duration_since(Instant::now()).min(POLL_INTERVAL),
        None => POLL_INTERVAL,
    }
}

fn poll_timers(core: &Arc<Mutex<Core>>) {
    if let Ok(mut core) = core.lock() {
        core.poll_timers(Instant::now());
    }
}

/// Starts the thread that reads stdin and feeds [`Core`].
#[cfg(unix)]
pub fn spawn_reader(core: Arc<Mutex<Core>>, _sink: TerminalSink) -> ReaderThread {
    use rustix::event::{PollFd, PollFlags, Timespec, poll};

    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = stop.clone();
    let handle = std::thread::Builder::new()
        .name("pi-tui-input".into())
        .spawn(move || {
            let mut decoder = Utf8Decoder::default();
            let mut buf = [0u8; 4096];
            while !stop_flag.load(Ordering::SeqCst) {
                let timeout = wait_timeout(&core);
                let timespec = Timespec { tv_sec: timeout.as_secs() as _, tv_nsec: timeout.subsec_nanos() as _ };
                let stdin = rustix::stdio::stdin();
                let mut fds = [PollFd::new(&stdin, PollFlags::IN)];
                let ready = matches!(poll(&mut fds, Some(&timespec)), Ok(n) if n > 0);
                if ready && !stop_flag.load(Ordering::SeqCst) {
                    match rustix::io::read(stdin, &mut buf) {
                        Ok(0) => std::thread::sleep(POLL_INTERVAL),
                        Ok(n) => {
                            let text = decoder.decode(&buf[..n]);
                            if !text.is_empty()
                                && let Ok(mut core) = core.lock()
                            {
                                core.feed(&text, Instant::now());
                            }
                        }
                        Err(rustix::io::Errno::INTR | rustix::io::Errno::AGAIN) => {}
                        Err(errno) => {
                            super::report_terminal_error(&std::io::Error::from(errno));
                            std::thread::sleep(POLL_INTERVAL);
                        }
                    }
                }
                poll_timers(&core);
            }
        })
        .expect("spawn input thread");
    ReaderThread { stop, handle: Some(handle) }
}

/// Starts the thread that reads console input records, forwards VT text, and reports resizes.
#[cfg(windows)]
pub fn spawn_reader(core: Arc<Mutex<Core>>, sink: TerminalSink) -> ReaderThread {
    use crossterm_winapi::{Console, Handle, InputRecord};

    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = stop.clone();
    let handle = std::thread::Builder::new()
        .name("pi-tui-input".into())
        .spawn(move || {
            let Ok(console) = Handle::current_in_handle().map(Console::from) else { return };
            let mut high_surrogate: Option<u16> = None;
            let mut last_size = super::tty::size();
            let mut last_size_check = Instant::now();
            while !stop_flag.load(Ordering::SeqCst) {
                if last_size_check.elapsed() >= Duration::from_millis(250) {
                    last_size_check = Instant::now();
                    let size = super::tty::size();
                    if size != last_size {
                        last_size = size;
                        sink.resize();
                    }
                }
                let available = console.number_of_console_input_events().unwrap_or(0);
                if available == 0 {
                    std::thread::sleep(wait_timeout(&core).max(Duration::from_millis(5)));
                    poll_timers(&core);
                    continue;
                }
                let Ok(records) = console.read_console_input() else { continue };
                let mut text = String::new();
                for record in records {
                    match record {
                        InputRecord::KeyEvent(key) if key.key_down => {
                            for _ in 0..key.repeat_count.max(1) {
                                if key.u_char != 0 {
                                    text.push_str(&decode_utf16_units(&mut high_surrogate, &[key.u_char]));
                                } else if let Some(sequence) = windows_key_sequence(key.virtual_key_code) {
                                    text.push_str(sequence);
                                }
                            }
                        }
                        InputRecord::WindowBufferSizeEvent(_) => sink.resize(),
                        _ => {}
                    }
                }
                if !text.is_empty()
                    && let Ok(mut core) = core.lock()
                {
                    core.feed(&text, Instant::now());
                }
                poll_timers(&core);
            }
        })
        .expect("spawn input thread");
    ReaderThread { stop, handle: Some(handle) }
}

/// Decodes UTF-16 code units, keeping a trailing high surrogate for the next call.
pub fn decode_utf16_units(high_surrogate: &mut Option<u16>, units: &[u16]) -> String {
    let mut all: Vec<u16> = high_surrogate.take().into_iter().collect();
    all.extend_from_slice(units);
    if let Some(&last) = all.last()
        && (0xD800..=0xDBFF).contains(&last)
    {
        *high_surrogate = all.pop();
    }
    char::decode_utf16(all).map(|c| c.unwrap_or('\u{FFFD}')).collect()
}

/// Converts Win32 virtual-key codes without Unicode characters to the legacy VT sequences that
/// the shared key parser already understands. Classic Console input records report navigation
/// and function keys this way (with a zero Unicode character).
#[cfg(any(windows, test))]
fn windows_key_sequence(virtual_key_code: u16) -> Option<&'static str> {
    Some(match virtual_key_code {
        0x21 => "\x1b[5~",  // VK_PRIOR
        0x22 => "\x1b[6~",  // VK_NEXT
        0x23 => "\x1b[F",   // VK_END
        0x24 => "\x1b[H",   // VK_HOME
        0x25 => "\x1b[D",   // VK_LEFT
        0x26 => "\x1b[A",   // VK_UP
        0x27 => "\x1b[C",   // VK_RIGHT
        0x28 => "\x1b[B",   // VK_DOWN
        0x2D => "\x1b[2~",  // VK_INSERT
        0x2E => "\x1b[3~",  // VK_DELETE
        0x70 => "\x1bOP",   // VK_F1
        0x71 => "\x1bOQ",   // VK_F2
        0x72 => "\x1bOR",   // VK_F3
        0x73 => "\x1bOS",   // VK_F4
        0x74 => "\x1b[15~", // VK_F5
        0x75 => "\x1b[17~", // VK_F6
        0x76 => "\x1b[18~", // VK_F7
        0x77 => "\x1b[19~", // VK_F8
        0x78 => "\x1b[20~", // VK_F9
        0x79 => "\x1b[21~", // VK_F10
        0x7A => "\x1b[23~", // VK_F11
        0x7B => "\x1b[24~", // VK_F12
        _ => return None,
    })
}

#[cfg(test)]
mod windows_key_sequence_tests {
    use super::windows_key_sequence;

    #[test]
    fn maps_navigation_and_function_keys_to_legacy_sequences() {
        for (virtual_key, expected) in [
            (0x21, "\x1b[5~"),
            (0x22, "\x1b[6~"),
            (0x23, "\x1b[F"),
            (0x24, "\x1b[H"),
            (0x25, "\x1b[D"),
            (0x26, "\x1b[A"),
            (0x27, "\x1b[C"),
            (0x28, "\x1b[B"),
            (0x2D, "\x1b[2~"),
            (0x2E, "\x1b[3~"),
            (0x70, "\x1bOP"),
            (0x71, "\x1bOQ"),
            (0x72, "\x1bOR"),
            (0x73, "\x1bOS"),
            (0x74, "\x1b[15~"),
            (0x75, "\x1b[17~"),
            (0x76, "\x1b[18~"),
            (0x77, "\x1b[19~"),
            (0x78, "\x1b[20~"),
            (0x79, "\x1b[21~"),
            (0x7A, "\x1b[23~"),
            (0x7B, "\x1b[24~"),
        ] {
            assert_eq!(windows_key_sequence(virtual_key), Some(expected), "VK {virtual_key:#04x}");
        }
    }

    #[test]
    fn ignores_virtual_keys_without_a_terminal_sequence() {
        assert_eq!(windows_key_sequence(0x41), None); // VK_A produces text via u_char.
        assert_eq!(windows_key_sequence(0x10), None); // VK_SHIFT is a modifier, not input text.
    }
}
