// SPDX-License-Identifier: Apache-2.0
// Portions Copyright Convai Innovations (ported from laya 0.3.10, Apache-2.0; see this plugin's NOTICE)

//! Port of `laya/lang.py` (laya 0.3.10): dependency-free script and Latin-language detection used to
//! route between the two checkpoints. Line for line, including its Python string semantics (via
//! [`crate::py`]); [`analyse`] returns the same dict the reference puts into `routing.detection`.

use crate::py;
use serde_json::{Map, Value, json};
use std::collections::{BTreeSet, HashSet};
use std::sync::OnceLock;

/// `_SCRIPT_RANGES`, in the reference's order.
const SCRIPT_RANGES: &[(&str, &[(u32, u32)])] = &[
    ("greek", &[(0x0370, 0x03FF), (0x1F00, 0x1FFF)]),
    (
        "cyrillic",
        &[(0x0400, 0x052F), (0x2DE0, 0x2DFF), (0xA640, 0xA69F)],
    ),
    ("armenian", &[(0x0530, 0x058F)]),
    ("hebrew", &[(0x0590, 0x05FF)]),
    (
        "arabic",
        &[
            (0x0600, 0x06FF),
            (0x0750, 0x077F),
            (0x08A0, 0x08FF),
            (0xFB50, 0xFDFF),
            (0xFE70, 0xFEFF),
        ],
    ),
    ("devanagari", &[(0x0900, 0x097F), (0xA8E0, 0xA8FF)]),
    ("bengali", &[(0x0980, 0x09FF)]),
    ("gurmukhi", &[(0x0A00, 0x0A7F)]),
    ("gujarati", &[(0x0A80, 0x0AFF)]),
    ("oriya", &[(0x0B00, 0x0B7F)]),
    ("tamil", &[(0x0B80, 0x0BFF)]),
    ("telugu", &[(0x0C00, 0x0C7F)]),
    ("kannada", &[(0x0C80, 0x0CFF)]),
    ("malayalam", &[(0x0D00, 0x0D7F)]),
    ("sinhala", &[(0x0D80, 0x0DFF)]),
    ("thai", &[(0x0E00, 0x0E7F)]),
    ("lao", &[(0x0E80, 0x0EFF)]),
    ("tibetan", &[(0x0F00, 0x0FFF)]),
    ("myanmar", &[(0x1000, 0x109F)]),
    ("georgian", &[(0x10A0, 0x10FF)]),
    ("ethiopic", &[(0x1200, 0x137F)]),
    ("khmer", &[(0x1780, 0x17FF)]),
    (
        "hangul",
        &[(0x1100, 0x11FF), (0x3130, 0x318F), (0xAC00, 0xD7AF)],
    ),
    (
        "kana",
        &[(0x3040, 0x309F), (0x30A0, 0x30FF), (0x31F0, 0x31FF)],
    ),
    (
        "han",
        &[(0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF)],
    ),
];

/// `_STOP`, in the reference's (insertion) order.
const STOP: &[(&str, &[&str])] = &[
    (
        "en",
        &[
            "the", "and", "is", "are", "was", "were", "to", "of", "in", "for", "with", "that",
            "this", "it", "you", "have", "has", "not", "but", "on", "at", "be", "as", "from",
            "will", "can", "would", "there", "their", "what", "which", "please", "we", "i",
        ],
    ),
    (
        "fr",
        &[
            "le", "la", "les", "des", "une", "est", "pour", "dans", "que", "qui", "avec", "sur",
            "pas", "plus", "nous", "vous", "être", "cette", "mais", "sont", "ont", "aux", "ce",
            "et", "du", "au", "ou", "je", "tu", "il", "elle", "ils", "elles", "mon", "ton", "ma",
            "ta", "sa", "mes", "tes", "ses", "ces", "deux", "trois", "très", "bien", "tout",
            "tous", "toute", "fait", "veux", "veut", "peux", "peut", "dois", "doit", "merci",
            "bonjour", "jour", "jours", "mois", "fois", "quand", "comment", "pourquoi", "alors",
            "donc",
        ],
    ),
    (
        "de",
        &[
            "der", "die", "das", "und", "ist", "ein", "eine", "den", "dem", "nicht", "mit", "für",
            "auf", "von", "zu", "sich", "auch", "werden", "wurde", "haben", "sind", "oder", "aber",
        ],
    ),
    (
        "es",
        &[
            "el", "los", "las", "que", "por", "con", "para", "una", "es", "se", "del", "como",
            "pero", "son", "está", "este", "esta", "todo", "más", "muy", "hay", "sus", "la", "un",
            "y", "al", "lo", "le", "les", "su", "mi", "tu", "nos", "ni", "dos", "tres", "fue",
            "fueron", "ser", "tiene", "tienen", "tengo", "puede", "pueden", "quiero", "necesito",
            "hemos", "han", "sobre", "entre", "cuando", "donde", "porque", "aunque", "también",
            "ya", "eso", "esto", "esa", "ese", "nada", "algo", "aquí", "hoy", "gracias",
        ],
    ),
    (
        "pt",
        &[
            "os", "as", "que", "em", "um", "uma", "para", "com", "não", "é", "se", "do", "da",
            "dos", "das", "mas", "são", "está", "este", "esta", "muito", "pelo", "pela", "o", "e",
            "na", "nas", "nos", "ao", "aos", "por", "foi", "era", "ser", "sou", "tem", "tenho",
            "pode", "podem", "quero", "preciso", "eu", "meu", "minha", "seu", "sua", "isso",
            "isto", "aqui", "ali", "como", "quando", "onde", "porque", "mais", "já", "ainda",
            "agora", "hoje", "ontem", "dois", "três", "tudo", "nada", "obrigado", "olá", "você",
            "vocês", "voce", "voces", "vc", "vcs", "nao", "sao", "ja", "até", "tá", "pra",
            "gostaria", "obrigada", "também", "tambem", "estou", "estamos", "meus", "minhas",
            "nosso", "nossa", "consigo", "cadê", "boa", "tarde", "noite", "depois", "antes",
            "então", "entao", "ninguém", "ninguem", "alguém", "alguem", "nenhum", "nenhuma",
            "estava", "ficou", "fiz", "deu",
        ],
    ),
    (
        "it",
        &[
            "il", "lo", "gli", "che", "di", "per", "con", "non", "è", "si", "del", "della", "sono",
            "questo", "questa", "anche", "come", "più", "sono", "nella", "alla", "la", "le", "un",
            "uno", "una", "e", "ed", "o", "da", "su", "tra", "fra", "mi", "ci", "ne", "ho", "hai",
            "ha", "abbiamo", "avete", "hanno", "era", "stato", "stata", "devo", "deve", "devono",
            "voglio", "vorrei", "mio", "mia", "tuo", "sua", "quando", "dove", "perche", "molto",
            "poco", "sempre", "mai", "già", "ancora", "adesso", "oggi", "ieri", "grazie", "ciao",
            "scusa", "nel", "nell", "negli", "sul", "sulla", "sulle", "dal", "dalla", "dallo",
            "dagli", "dei", "delle", "dello", "degli", "agli", "alle", "col",
        ],
    ),
    (
        "nl",
        &[
            "het", "een", "van", "is", "op", "te", "dat", "niet", "met", "voor", "zijn", "aan",
            "door", "maar", "ook", "worden", "deze", "naar", "wordt",
        ],
    ),
    (
        "ro",
        &[
            "și", "să", "este", "sunt", "care", "pentru", "din", "dar", "după", "până", "fără",
            "ale", "lui", "în", "fost", "acum", "vreau", "trebuie", "foarte", "acest", "această",
            "acesta", "aceasta", "mi", "ți", "vă", "nu",
        ],
    ),
    (
        "bn",
        &[
            "ami",
            "amar",
            "amake",
            "amra",
            "amader",
            "apni",
            "apnar",
            "apnake",
            "apnara",
            "tumi",
            "tomar",
            "tomake",
            "tomra",
            "tader",
            "ota",
            "eita",
            "oita",
            "ekta",
            "ei",
            "oi",
            "ki",
            "keno",
            "kivabe",
            "kibhabe",
            "kothay",
            "kokhon",
            "kobe",
            "koto",
            "kintu",
            "jodi",
            "tahole",
            "ar",
            "theke",
            "jonno",
            "sathe",
            "shathe",
            "diye",
            "niye",
            "moddhe",
            "kore",
            "korte",
            "korchi",
            "korsi",
            "korbo",
            "korechi",
            "koreche",
            "korun",
            "koren",
            "korlam",
            "hobe",
            "hoyeche",
            "hoise",
            "hocche",
            "hoyni",
            "chai",
            "chaina",
            "lagbe",
            "parchi",
            "parbo",
            "parchina",
            "peyechi",
            "paini",
            "dite",
            "dilam",
            "diyechi",
            "nai",
            "khub",
            "onek",
            "ekhon",
            "akhon",
            "ekhono",
            "abar",
            "ekbar",
            "duibar",
            "ajke",
            "kalke",
            "taka",
            "bhalo",
            "valo",
            "kharap",
            "shomossa",
            "somossa",
            "dhonnobad",
            "bhai",
            "shob",
            "keu",
            "kichu",
            "bolte",
            "bolun",
            "parben",
            "asbe",
            "jabe",
            "pabo",
            "ferot",
            "dorkar",
            "hoye",
            "geche",
            "gese",
        ],
    ),
    (
        "az",
        &[
            "və",
            "ve",
            "bir",
            "bu",
            "üçün",
            "ucun",
            "ilə",
            "ile",
            "olan",
            "olub",
            "olmasa",
            "var",
            "yox",
            "yoxdur",
            "mən",
            "sən",
            "biz",
            "siz",
            "onlar",
            "daha",
            "çox",
            "cox",
            "hər",
            "nə",
            "kimi",
            "görə",
            "sonra",
            "əgər",
            "eger",
            "deyil",
            "lakin",
            "amma",
            "ancaq",
            "Apple M-series\u{131}q",
            "artiq",
            "də",
            "isə",
            "həm",
            "yalnız",
            "yalniz",
        ],
    ),
];

/// `_NON_EN_DIACRITICS`.
const NON_EN_DIACRITICS: &str = concat!(
    "àâäãáåçéèêëíìîïñóòôöõøúùûüýÿßæœ",
    "ăâîșțşţ",
    "ąćęłńśźż",
    "čďěňřšťůž",
    "őű",
    "ğı",
    "āēģīķļņūž",
    "đ",
    "ə"
);

/// `NON_EN_DIACRITIC_RATE`.
pub const NON_EN_DIACRITIC_RATE: f64 = 0.02;
/// `NON_LATIN_FRACTION`, `NON_LATIN_MIN_FRACTION`, `NON_LATIN_MIN_LETTERS`.
pub const NON_LATIN_FRACTION: f64 = 0.2;
pub const NON_LATIN_MIN_FRACTION: f64 = 0.1;
pub const NON_LATIN_MIN_LETTERS: i64 = 10;

struct Tables {
    stop: Vec<(&'static str, HashSet<&'static str>)>,
    shared: HashSet<&'static str>,
    diacritics: HashSet<char>,
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let stop: Vec<(&'static str, HashSet<&'static str>)> = STOP
            .iter()
            .map(|(lg, words)| (*lg, words.iter().copied().collect()))
            .collect();
        let mut shared = HashSet::new();
        let all: BTreeSet<&str> = stop.iter().flat_map(|(_, s)| s.iter().copied()).collect();
        for w in all {
            if stop.iter().filter(|(_, s)| s.contains(w)).count() > 1 {
                shared.insert(w);
            }
        }
        Tables {
            stop,
            shared,
            diacritics: NON_EN_DIACRITICS.chars().collect(),
        }
    })
}

/// `_iter_text`: the string leaves of a state, depth-first, at most 6 levels deep.
fn iter_text<'a>(state: &'a Value, depth: usize, out: &mut Vec<&'a str>) {
    if depth > 6 {
        return;
    }
    match state {
        Value::String(s) => out.push(s),
        Value::Object(m) => {
            for v in m.values() {
                iter_text(v, depth + 1, out);
            }
        }
        Value::Array(a) => {
            for v in a {
                iter_text(v, depth + 1, out);
            }
        }
        _ => {}
    }
}

/// `state_text(state)`: `" ".join(_iter_text(state))[:4000]` (code points).
pub fn state_text(state: Option<&Value>) -> String {
    let mut parts = Vec::new();
    if let Some(s) = state {
        iter_text(s, 0, &mut parts);
    }
    parts.join(" ").chars().take(4000).collect()
}

fn latin_like(cp: u32, latin_below: u32) -> bool {
    cp < latin_below
        || (0x1E00..=0x1EFF).contains(&cp)
        || (0xFF21..=0xFF3A).contains(&cp)
        || (0xFF41..=0xFF5A).contains(&cp)
}

fn named_script(cp: u32) -> Option<&'static str> {
    SCRIPT_RANGES
        .iter()
        .find(|(_, ranges)| ranges.iter().any(|&(lo, hi)| lo <= cp && cp <= hi))
        .map(|(name, _)| *name)
}

/// Insertion-ordered counter (a Python dict of counts).
#[derive(Default)]
struct Counts(Vec<(&'static str, i64)>);

impl Counts {
    fn add(&mut self, k: &'static str) {
        match self.0.iter_mut().find(|(n, _)| *n == k) {
            Some((_, c)) => *c += 1,
            None => self.0.push((k, 1)),
        }
    }
    fn set(&mut self, k: &'static str, v: i64) {
        match self.0.iter_mut().find(|(n, _)| *n == k) {
            Some((_, c)) => *c = v,
            None => self.0.push((k, v)),
        }
    }
    fn total(&self) -> i64 {
        self.0.iter().map(|(_, c)| c).sum()
    }
    /// `max(d.items(), key=value)`: the first maximum in insertion order.
    fn argmax(&self) -> Option<&'static str> {
        let mut best: Option<(&'static str, i64)> = None;
        for &(k, v) in &self.0 {
            if best.is_none_or(|(_, b)| v > b) {
                best = Some((k, v));
            }
        }
        best.map(|(k, _)| k)
    }
}

fn classify(ch: char) -> Option<&'static str> {
    if !py::is_alpha(ch) {
        return None;
    }
    let cp = ch as u32;
    if latin_like(cp, 0x02B0) {
        return Some("latin");
    }
    Some(named_script(cp).unwrap_or("other"))
}

/// `detect_script(text)`.
pub fn detect_script(text: &str) -> &'static str {
    let mut counts = Counts::default();
    let mut latin = 0i64;
    for ch in text.chars() {
        match classify(ch) {
            None => {}
            Some("latin") => latin += 1,
            Some(s) => counts.add(s),
        }
    }
    counts.set("latin", latin);
    if counts.total() == 0 {
        return "unknown";
    }
    counts.argmax().unwrap_or("unknown")
}

/// `script_profile(text)`: fraction of letters per script, `latin` first, then by first appearance.
pub fn script_profile(text: &str) -> Vec<(&'static str, f64)> {
    let mut counts = Counts::default();
    counts.set("latin", 0);
    for ch in text.chars() {
        if let Some(s) = classify(ch) {
            counts.add(s);
        }
    }
    let total = counts.total();
    if total == 0 {
        return Vec::new();
    }
    counts
        .0
        .iter()
        .filter(|(_, v)| *v != 0)
        .map(|&(k, v)| (k, v as f64 / total as f64))
        .collect()
}

/// `_script_of(ch)`: the named non-Latin script of one letter (note the 0x0250 bound, unlike
/// `detect_script`'s 0x02B0), or `None`.
fn script_of(ch: char) -> Option<&'static str> {
    let cp = ch as u32;
    if latin_like(cp, 0x0250) {
        return None;
    }
    named_script(cp)
}

/// `_non_latin_words(text)`.
pub fn non_latin_words(text: &str) -> Vec<String> {
    let mut runs: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut script: Option<&'static str> = None;
    for ch in text.chars() {
        if py::is_combining(ch) {
            continue;
        }
        let s = script_of(ch);
        if s.is_some() && s == script {
            cur.push(ch);
            continue;
        }
        if !cur.is_empty() {
            runs.push(std::mem::take(&mut cur));
        }
        if s.is_some() {
            cur.push(ch);
            script = s;
        } else {
            cur.clear();
            script = None;
        }
    }
    if !cur.is_empty() {
        runs.push(cur);
    }
    runs.into_iter()
        .filter(|w| w.chars().count() >= 2 && !w.chars().next().is_some_and(py::is_upper))
        .collect()
}

/// `_IDENTIFIER.sub(" ", text)` with `_IDENTIFIER = [\w-]*(?:[.@][\w-]+)+`.
fn strip_identifiers(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < n {
        if let Some(end) = identifier_at(&chars, i) {
            out.push(' ');
            i = end;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

/// End of the (greedy, leftmost) `_IDENTIFIER` match starting at `i`, if any. `[\w-]` excludes `.`
/// and `@`, so the greedy match never needs to backtrack.
fn identifier_at(chars: &[char], i: usize) -> Option<usize> {
    let n = chars.len();
    let mut j = i;
    while j < n && py::is_word_or_hyphen(chars[j]) {
        j += 1;
    }
    let mut groups = 0;
    loop {
        if j < n && (chars[j] == '.' || chars[j] == '@') {
            let mut k = j + 1;
            while k < n && py::is_word_or_hyphen(chars[k]) {
                k += 1;
            }
            if k > j + 1 {
                j = k;
                groups += 1;
                continue;
            }
        }
        break;
    }
    (groups > 0).then_some(j)
}

/// `_WORD.findall(s)` with `_WORD = [^\W\d_]+`.
fn words_of(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if py::is_word_letter(ch) {
            cur.push(ch);
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// `latin_profile(text)`.
#[derive(Debug, Clone, PartialEq)]
pub struct LatinProfile {
    pub language: Option<&'static str>,
    pub english_hits: usize,
    pub diacritic_rate: f64,
    pub looks_non_english: bool,
}

/// `latin_profile(text)`.
pub fn latin_profile(text: &str) -> LatinProfile {
    let t = tables();
    let words_src = py::lower(&strip_identifiers(text).replace('İ', "i"));
    let words = words_of(&words_src);
    let lowered = py::lower(text);
    let n_lowered = lowered.chars().count();
    let diac = lowered.chars().filter(|c| t.diacritics.contains(c)).count();
    let diac_rate = diac as f64 / n_lowered.max(1) as f64;
    let non_english = diac_rate >= NON_EN_DIACRITIC_RATE;
    if words.len() < 4 {
        return LatinProfile {
            language: None,
            english_hits: 0,
            diacritic_rate: diac_rate,
            looks_non_english: non_english,
        };
    }
    let scores: Vec<(&'static str, usize)> = t
        .stop
        .iter()
        .map(|(lg, sw)| {
            (
                *lg,
                words.iter().filter(|w| sw.contains(w.as_str())).count(),
            )
        })
        .collect();
    let en = scores
        .iter()
        .find(|(lg, _)| *lg == "en")
        .map_or(0, |(_, s)| *s);
    let word_set: HashSet<&str> = words.iter().map(String::as_str).collect();
    let mut best: Option<(&'static str, usize)> = None;
    for ((lg, s), (_, sw)) in scores.iter().zip(&t.stop) {
        if *lg == "en" {
            continue;
        }
        let evidenced = word_set
            .iter()
            .any(|w| sw.contains(w) && !t.shared.contains(w));
        if evidenced && best.is_none_or(|(_, b)| *s > b) {
            best = Some((lg, *s));
        }
    }
    let (best_lg, best) = match best {
        Some((lg, s)) => (Some(lg), s),
        None => (None, 0),
    };
    let language =
        if best_lg.is_some() && (best >= 2.max(en + 2) || (non_english && best >= 2.max(en))) {
            best_lg
        } else if en > 0 && !non_english {
            Some("en")
        } else {
            None
        };
    LatinProfile {
        language,
        english_hits: en,
        diacritic_rate: diac_rate,
        looks_non_english: non_english,
    }
}

/// The detection result of `analyse(state)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    pub script: &'static str,
    pub script_profile: Vec<(&'static str, f64)>,
    pub language: Option<&'static str>,
    pub is_english: bool,
    pub language_undecided: bool,
    pub diacritic_rate: f64,
    pub non_latin_fraction: f64,
}

impl Detection {
    /// The dict as the reference serialises it (key order kept).
    pub fn to_json(&self) -> Value {
        let mut prof = Map::new();
        for (k, v) in &self.script_profile {
            prof.insert((*k).to_string(), json!(v));
        }
        json!({
            "script": self.script,
            "script_profile": prof,
            "language": self.language,
            "is_english": self.is_english,
            "language_undecided": self.language_undecided,
            "diacritic_rate": self.diacritic_rate,
            "non_latin_fraction": self.non_latin_fraction,
        })
    }
}

/// `analyse(state)`.
pub fn analyse(state: Option<&Value>) -> Detection {
    let text = state_text(state);
    let prof = script_profile(&text);
    let mut script = detect_script(&text);
    let get = |k: &str| prof.iter().find(|(n, _)| *n == k).map(|(_, v)| *v);
    let non_latin = if prof.is_empty() {
        0.0
    } else {
        py::round_ndigits(1.0 - get("latin").unwrap_or(0.0), 4)
    };
    let n_alpha = text.chars().filter(|&c| py::is_alpha(c)).count() as f64;
    let n_non_latin = (non_latin * n_alpha).round_ties_even() as i64;
    if script == "latin"
        && !non_latin_words(&text).is_empty()
        && (non_latin >= NON_LATIN_FRACTION
            || (non_latin >= NON_LATIN_MIN_FRACTION && n_non_latin >= NON_LATIN_MIN_LETTERS))
    {
        let mut best: Option<(&'static str, f64)> = None;
        for &(s, v) in &prof {
            if s != "latin" && best.is_none_or(|(_, b)| v > b) {
                best = Some((s, v));
            }
        }
        if let Some((s, _)) = best {
            script = s;
        }
    }
    if script == "unknown" {
        return Detection {
            script: "unknown",
            script_profile: prof,
            language: None,
            is_english: true,
            language_undecided: true,
            diacritic_rate: 0.0,
            non_latin_fraction: 0.0,
        };
    }
    if script != "latin" {
        return Detection {
            script,
            script_profile: prof,
            language: None,
            is_english: false,
            language_undecided: true,
            diacritic_rate: 0.0,
            non_latin_fraction: non_latin,
        };
    }
    let lp = latin_profile(&text);
    let undecided = lp.language.is_none();
    let english = lp.language == Some("en") || (undecided && !lp.looks_non_english);
    Detection {
        script: "latin",
        script_profile: prof,
        language: lp.language,
        is_english: english,
        language_undecided: undecided,
        diacritic_rate: py::round_ndigits(lp.diacritic_rate, 4),
        non_latin_fraction: non_latin,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(s: &str) -> Detection {
        analyse(Some(&Value::String(s.into())))
    }

    #[test]
    fn scripts_and_languages() {
        assert_eq!(det("Привет, как дела?").script, "cyrillic");
        let en = det("Please book a table for two at the Italian place.");
        assert_eq!(en.language, Some("en"));
        assert!(en.is_english);
        let cs = det("Prosím, zarezervujte stůl pro dva v italské restauraci v pátek.");
        assert!(!cs.is_english, "{cs:?}");
        let empty = det("");
        assert_eq!(empty.script, "unknown");
        assert!(empty.script_profile.is_empty());
        let fr = det("Je veux annuler mon abonnement pour le mois prochain, merci.");
        assert_eq!(fr.language, Some("fr"));
    }

    #[test]
    fn identifiers_are_not_prose() {
        assert_eq!(
            strip_identifiers("see github.com and a@b.cz now."),
            "see   and   now."
        );
        assert_eq!(strip_identifiers("end."), "end.");
        assert_eq!(strip_identifiers("x..y.z"), "x. ");
    }

    #[test]
    fn non_latin_words_skip_names_and_symbols() {
        assert!(non_latin_words("Set α to 0.05").is_empty());
        assert!(non_latin_words("Дмитрий Петрович").is_empty());
        assert_eq!(non_latin_words("we say привет"), vec!["привет".to_string()]);
        assert_eq!(non_latin_words("Влади\u{301}мир"), Vec::<String>::new());
    }

    #[test]
    fn shared_words_name_no_language() {
        let t = tables();
        assert!(t.shared.contains("la") && t.shared.contains("que"));
        assert!(!t.shared.contains("bonjour"));
    }
}
