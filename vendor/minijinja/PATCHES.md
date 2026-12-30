# minijinja 3.0.5, konyok patch

Upstream: crates.io `minijinja` 3.0.5, unchanged except resource limits for templates that come from
untrusted files. Chat templates ship inside model files (`tokenizer.chat_template`), so the template
is attacker-controlled input (docs/security.md). Upstream bounds instruction count (`fuel`), macro
recursion and `range()`, but one instruction can still allocate without bound, and formatting a value
recurses without a depth limit.

Hunks:

- `src/konyok_limits.rs` (new): a thread-local work budget, caps on one string (64 MiB) and one container
  (1M entries), a nesting limit (256), and the namespace rule (a namespace is never stored inside a
  sequence, map or namespace, so values cannot form reference cycles). Inert until
  `konyok_limits::set_budget(Some(..))` is called on the rendering thread and the environment has fuel;
  other users of the crate see upstream behaviour.
- `src/vm/mod.rs`: after every value-producing instruction the produced value is checked: its own size
  is capped and charged (`+`, `*`, `~`, slices); literals (`[..]`, `{..}`, `(..)`) and
  filter/method/function/object call results are also walked (nesting depth, no namespace inside,
  one unit per element visited). `Emit` charges its output; `SetAttr` refuses to store a namespace.
- `src/value/object.rs`: `default_render` (Display/Debug of maps and sequences) holds a depth guard
  and charges every formatted entry, so shared subtrees (`[x, x]` doubled 40 times: 40 nodes, 2^40
  leaves) fail instead of exhausting memory or the stack.
- `src/filters.rs`: `replace`, `join`, `indent`, `slice`, `batch` check the size of their result
  before building it.
- `src/formatting.rs`: printf width / precision are allocation sizes: capped.
- `src/value/ops.rs`: string and sequence repetition capped by the same limits.

Regression tests: `crates/konyok-testkit/tests/chat_template_hostile.rs`.
