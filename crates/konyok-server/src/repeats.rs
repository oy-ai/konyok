// SPDX-License-Identifier: Apache-2.0

//! The stop for an answer that goes round in circles with its tool calls ([`RepeatStop`]).

use konyok_core::{Error, Result};
use std::collections::HashSet;

/// The start of the error of a stopped answer. Clients read this error in full: it names nothing inside
/// the server ([`crate::public_message`]).
pub(crate) const STOPPED: &str = "the answer was stopped, it seems to repeat itself without end";

/// When an answer counts as stuck (`[server]`, `0` = never).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepeatLimits {
    /// Calls that repeat an earlier call of the answer word for word, while at least half of its calls
    /// do. As many lines in a row that hold only a call's closing tag count as well.
    pub repeated: usize,
    /// Calls in one answer. It then ends normally after the last one.
    pub calls: usize,
}

/// Watches the text of one answer. It compares finished calls with each other, never the text inside
/// a call, so a file with many equal lines is no repetition.
#[derive(Debug)]
pub struct RepeatStop {
    limits: RepeatLimits,
    /// The tags around one call, and whether the tokenizer has it as a special token.
    tags: (&'static str, &'static str),
    is_special_tag: bool,
    /// The text since the last finished call.
    call: String,
    /// The text since the last line break.
    line: String,
    seen: HashSet<String>,
    calls: usize,
    repeated: usize,
    closing_lines: usize,
}

impl RepeatStop {
    pub fn new(
        limits: RepeatLimits,
        tags: (&'static str, &'static str),
        is_special_tag: bool,
    ) -> RepeatStop {
        RepeatStop {
            limits,
            tags,
            is_special_tag,
            call: String::new(),
            line: String::new(),
            seen: HashSet::new(),
            calls: 0,
            repeated: 0,
            closing_lines: 0,
        }
    }

    /// Take the text of one token (`is_special`: a special token's). True when the answer has as many
    /// calls as it may; an error when it repeats itself.
    pub fn push(&mut self, text: &str, is_special: bool) -> Result<bool> {
        self.call.push_str(text);
        self.count_closing_lines(text);
        if self.ends_call(text, is_special) {
            self.calls += 1;
            let call = std::mem::take(&mut self.call);
            let from = call.find(self.tags.0).unwrap_or_default();
            if !self.seen.insert(call[from..].trim().to_string()) {
                self.repeated += 1;
            }
        }
        self.check()
    }

    fn ends_call(&self, text: &str, is_special: bool) -> bool {
        if self.is_special_tag {
            return is_special && text == self.tags.1;
        }
        let reach = text.len() + self.tags.1.len();
        let from = self.call.len().saturating_sub(reach);
        self.call[self.call.floor_char_boundary(from)..].contains(self.tags.1)
    }

    fn count_closing_lines(&mut self, text: &str) {
        let mut parts = text.split('\n');
        self.line.push_str(parts.next().unwrap_or_default());
        for part in parts {
            match self.line.trim() {
                "" => {}
                line if line == self.tags.1 => self.closing_lines += 1,
                _ => self.closing_lines = 0,
            }
            self.line.clear();
            self.line.push_str(part);
        }
    }

    fn check(&self) -> Result<bool> {
        let RepeatLimits { repeated, calls } = self.limits;
        let mostly_repeats = 2 * self.repeated >= self.calls;
        let reason = if repeated > 0 && self.repeated >= repeated && mostly_repeats {
            format!("{} of its {} tool calls repeat", self.repeated, self.calls)
        } else if repeated > 0 && self.closing_lines >= repeated {
            format!("{} closing tags in a row", self.closing_lines)
        } else {
            return Ok(calls > 0 && self.calls >= calls);
        };
        Err(Error::Internal(format!("{STOPPED}: {reason}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: RepeatLimits = RepeatLimits {
        repeated: 16,
        calls: 64,
    };
    const END: &str = "</tool_call>";
    const TAGS: (&str, &str) = ("<tool_call>", END);

    /// After how many finished calls an answer with `calls` is stopped, and by which limit; the same with the
    /// closing tag as a token and as text in pieces.
    fn stopped_after(
        limits: RepeatLimits,
        calls: impl IntoIterator<Item = usize>,
    ) -> Option<(usize, &'static str)> {
        let mut token = RepeatStop::new(limits, TAGS, true);
        let mut spelled = RepeatStop::new(limits, TAGS, false);
        for stop in [&mut token, &mut spelled] {
            assert!(stop.push("I read the file.</think>", false).is_ok());
        }
        for (index, call) in calls.into_iter().enumerate() {
            let text = format!("\n<tool_call>\n<function=read>\n{call}\n</function>\n");
            for stop in [&mut token, &mut spelled] {
                assert!(stop.push(&text, false).is_ok());
            }
            assert!(spelled.push("</tool", false).is_ok());
            let stopped = token.push(END, true).ok();
            assert_eq!(spelled.push("_call>", false).ok(), stopped);
            match stopped {
                None => return Some((index + 1, "repeats")),
                Some(true) => return Some((index + 1, "calls")),
                Some(false) => {}
            }
        }
        None
    }

    #[test]
    fn stops_answers_that_mostly_repeat_calls() {
        assert_eq!(stopped_after(LIMITS, [7; 50]), Some((17, "repeats")));
        let cycle = (0..60).map(|index| index % 3);
        assert_eq!(stopped_after(LIMITS, cycle), Some((19, "repeats")));
        assert_eq!(stopped_after(LIMITS, (0..30).map(|index| index / 2)), None);
        let some_repeat = (0..63).map(|index| if index % 3 == 2 { 0 } else { index });
        assert_eq!(stopped_after(LIMITS, some_repeat), None);
        assert_eq!(stopped_after(LIMITS, 0..63), None);
        assert_eq!(stopped_after(LIMITS, 0..500), Some((64, "calls")));
        let off = RepeatLimits {
            repeated: 0,
            calls: 0,
        };
        assert_eq!(stopped_after(off, [7; 500]), None);
    }

    #[test]
    fn equal_lines_inside_a_call_are_no_repetition() {
        let mut stop = RepeatStop::new(LIMITS, TAGS, true);
        for lines in [
            "    }\n</div>\n| a | b |\n\n",
            "</parameter>\n</function>\n</tool_call>\n",
            "</div>\n",
        ] {
            assert!(stop.push(&lines.repeat(5000), false).is_ok());
        }
    }

    #[test]
    fn stops_a_run_of_closing_tags() {
        let mut stop = RepeatStop::new(LIMITS, TAGS, true);
        assert!(stop.push("ls</tool_response>\n", false).is_ok());
        for _ in 1..16 {
            for part in ["</tool", "_call>", "\n"] {
                assert!(stop.push(part, false).is_ok());
            }
        }
        assert!(stop.push("</tool_call>\n", false).is_err());
    }
}
