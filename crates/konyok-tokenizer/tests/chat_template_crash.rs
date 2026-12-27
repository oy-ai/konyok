// SPDX-License-Identifier: Apache-2.0

//! Regressions for chat templates that crashed the `chat_template` fuzz target.

use konyok_tokenizer::chat::{ChatMessage, ChatOptions, ChatTemplate, render};

/// In `{%}` the opening and closing delimiters share the `%`.
#[test]
fn overlapping_delimiters_are_a_load_error() {
    for source in [
        "{%}>'.format(x) %}\n{%- generation -%}{%- endgeneration -%}",
        "generation {%}",
    ] {
        assert!(ChatTemplate::new(source).is_err(), "{source:?}");
    }
}

/// A literal `{%}` inside a comment must not hide the `generation` tags after it.
#[test]
fn overlapping_delimiters_in_a_comment_keep_later_tags() -> konyok_core::Result<()> {
    let source = "{# {%} #}{%- generation -%}{{ messages[0].content }}{%- endgeneration -%}";
    let out = render(
        source,
        &[ChatMessage::new("user", "hi")],
        &ChatOptions::default(),
    )?;
    assert_eq!(out, "hi");
    Ok(())
}

/// A truncated `{%}` followed by whole tags on the next lines.
#[test]
fn truncated_tag_before_a_loop_is_a_load_error() {
    let source = "{%- if x -%}\n{%- else -%}\n    {%}\n{%- for m in messages %}\n\
                  {%- generation -%}{{ m.content }}{%- endgeneration -%}\n{%- endfor %}";
    assert!(ChatTemplate::new(source).is_err());
}
