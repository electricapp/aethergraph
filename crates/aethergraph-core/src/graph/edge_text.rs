//! Parallel reader for text edge lists: one `source destination` pair per
//! line, further fields ignored, `#` starting a comment.

use super::csr::NodeId;
use rayon::prelude::*;
use std::io::Read;
use std::str::FromStr;

/// Bytes read before each parallel parse, so memory beyond the edge arrays
/// stays at about one block however large the file is.
const BLOCK_BYTES: usize = 64 << 20;

/// Bytes per parse task within a block.
const TASK_BYTES: usize = 1 << 20;

/// Malformed lines collected before reading stops.
const MAX_REPORTED: usize = 10;

/// Column separator of an edge list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Delimiter {
    /// Any run of whitespace, so aligned columns parse cleanly.
    Whitespace,
    /// Exactly this byte between fields.
    Byte(u8),
}

impl Delimiter {
    /// Pick the separator from the first data line.
    fn detect(line: &[u8]) -> Self {
        if line.contains(&b'\t') {
            Self::Byte(b'\t')
        } else if line.contains(&b',') {
            Self::Byte(b',')
        } else {
            Self::Whitespace
        }
    }

    /// The first two fields of `line`, trimmed.
    fn two_fields(self, line: &[u8]) -> Option<(&[u8], &[u8])> {
        match self {
            Self::Byte(sep) => {
                let mut fields = line.split(|&b| b == sep);
                Some((fields.next()?.trim_ascii(), fields.next()?.trim_ascii()))
            }
            Self::Whitespace => {
                let mut fields = line
                    .split(u8::is_ascii_whitespace)
                    .filter(|field| !field.is_empty());
                Some((fields.next()?, fields.next()?))
            }
        }
    }
}

impl FromStr for Delimiter {
    type Err = String;

    /// `tab`, `comma`, `space`, or the separator character itself.
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "tab" => Ok(Self::Byte(b'\t')),
            "comma" => Ok(Self::Byte(b',')),
            "space" | " " => Ok(Self::Whitespace),
            _ => match s.as_bytes() {
                &[b] if b.is_ascii() && b != b'\n' && b != b'#' => Ok(Self::Byte(b)),
                _ => Err(format!(
                    "delimiter {s:?} is not tab, comma, space or a single ASCII character"
                )),
            },
        }
    }
}

/// How to read a text edge list.
#[derive(Debug, Clone, Copy)]
pub struct EdgeTextFormat {
    /// Every ID must be below this.
    pub num_nodes: usize,
    /// `None` detects it from the first data line, for the whole file.
    pub delimiter: Option<Delimiter>,
    /// Leading lines to ignore.
    pub skip_lines: usize,
}

/// Why a text edge list could not be read.
#[derive(Debug)]
pub enum EdgeTextError {
    Io(std::io::Error),
    /// One message per malformed line, each naming its line number; at most
    /// ten.
    Malformed(Vec<String>),
}

impl std::fmt::Display for EdgeTextError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "failed to read edge list: {e}"),
            Self::Malformed(lines) => f.write_str(&lines.join("; ")),
        }
    }
}

impl std::error::Error for EdgeTextError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Malformed(_) => None,
        }
    }
}

impl From<std::io::Error> for EdgeTextError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Read every edge of `input` as parallel `(src, dst)` arrays. `progress`
/// hears the running edge count after each block.
pub fn read_edge_text(
    input: impl Read,
    format: &EdgeTextFormat,
    progress: impl FnMut(usize),
) -> Result<(Vec<NodeId>, Vec<NodeId>), EdgeTextError> {
    read_blocks(input, format, progress, BLOCK_BYTES, TASK_BYTES)
}

/// Edges and errors of a run of whole lines.
#[derive(Default)]
struct Parsed {
    src: Vec<NodeId>,
    dst: Vec<NodeId>,
    lines: usize,
    /// `(line index within the run, message)`.
    errors: Vec<(usize, String)>,
}

fn read_blocks(
    mut input: impl Read,
    format: &EdgeTextFormat,
    mut progress: impl FnMut(usize),
    block_bytes: usize,
    task_bytes: usize,
) -> Result<(Vec<NodeId>, Vec<NodeId>), EdgeTextError> {
    let (mut src, mut dst) = (Vec::new(), Vec::new());
    let mut errors = Vec::new();
    let mut delimiter = format.delimiter;
    let mut skip = format.skip_lines;
    let mut lines_before = 0;
    let mut buf = Vec::with_capacity(block_bytes);
    loop {
        let read = input
            .by_ref()
            .take(block_bytes as u64)
            .read_to_end(&mut buf)?;
        let at_end = read < block_bytes;
        // Whole lines only; a partial last line waits for the next block.
        let whole = if at_end {
            buf.len()
        } else {
            buf.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1)
        };
        let mut block = &buf[..whole];
        while skip > 0 && !block.is_empty() {
            let end = block
                .iter()
                .position(|&b| b == b'\n')
                .map_or(block.len(), |i| i + 1);
            block = &block[end..];
            skip -= 1;
            lines_before += 1;
        }
        if delimiter.is_none() {
            delimiter = block
                .split(|&b| b == b'\n')
                .map(data)
                .find(|line| !line.is_empty())
                .map(Delimiter::detect);
        }
        // Without a delimiter the block holds no data line to parse.
        let delim = delimiter.unwrap_or(Delimiter::Whitespace);
        let parts: Vec<Parsed> = split_lines(block, task_bytes)
            .into_par_iter()
            .map(|lines| parse_lines(lines, delim, format.num_nodes))
            .collect();
        for part in parts {
            src.extend_from_slice(&part.src);
            dst.extend_from_slice(&part.dst);
            let numbered = part
                .errors
                .into_iter()
                .map(|(line, message)| format!("{message} at line {}", lines_before + line + 1));
            errors.extend(numbered.take(MAX_REPORTED - errors.len()));
            lines_before += part.lines;
        }
        if errors.len() >= MAX_REPORTED || (at_end && !errors.is_empty()) {
            return Err(EdgeTextError::Malformed(errors));
        }
        progress(src.len());
        if at_end {
            return Ok((src, dst));
        }
        buf.drain(..whole);
    }
}

/// Split `block` after newlines into runs of at least `task_bytes`.
fn split_lines(block: &[u8], task_bytes: usize) -> Vec<&[u8]> {
    let mut runs = Vec::with_capacity(block.len() / task_bytes + 1);
    let mut rest = block;
    while !rest.is_empty() {
        let end = rest
            .iter()
            .skip(task_bytes)
            .position(|&b| b == b'\n')
            .map_or(rest.len(), |i| task_bytes + i + 1);
        let (run, tail) = rest.split_at(end);
        runs.push(run);
        rest = tail;
    }
    runs
}

/// The part of `line` before any comment, trimmed.
fn data(line: &[u8]) -> &[u8] {
    let end = line.iter().position(|&b| b == b'#').unwrap_or(line.len());
    line[..end].trim_ascii()
}

fn parse_lines(run: &[u8], delim: Delimiter, num_nodes: usize) -> Parsed {
    let mut out = Parsed::default();
    // The run ends with its last line's newline, which starts no new line.
    let run = run.strip_suffix(b"\n").unwrap_or(run);
    for (index, line) in run.split(|&b| b == b'\n').enumerate() {
        out.lines = index + 1;
        let line = data(line);
        if line.is_empty() || out.errors.len() >= MAX_REPORTED {
            continue;
        }
        match parse_edge(line, delim, num_nodes) {
            Ok((s, d)) => {
                out.src.push(s);
                out.dst.push(d);
            }
            Err(message) => out.errors.push((index, message)),
        }
    }
    out
}

fn parse_edge(line: &[u8], delim: Delimiter, num_nodes: usize) -> Result<(NodeId, NodeId), String> {
    let Some((s, d)) = delim.two_fields(line) else {
        return Err(format!(
            "expected at least 2 fields in {:?}",
            String::from_utf8_lossy(line)
        ));
    };
    Ok((
        parse_id(s, "source", num_nodes)?,
        parse_id(d, "destination", num_nodes)?,
    ))
}

fn parse_id(field: &[u8], end: &str, num_nodes: usize) -> Result<NodeId, String> {
    let shown = || String::from_utf8_lossy(field);
    let digits = field.strip_prefix(b"+").unwrap_or(field);
    let mut value = Some(0usize);
    for &b in digits {
        if !b.is_ascii_digit() {
            value = None;
            break;
        }
        // Saturating keeps an overlong ID out of range.
        value = value.map(|v| v.saturating_mul(10).saturating_add(usize::from(b - b'0')));
    }
    match value {
        Some(id) if !digits.is_empty() && id < num_nodes => {
            NodeId::try_from(id).map_err(|_| format!("{end} node {id} exceeds the u32 id range"))
        }
        Some(_) if !digits.is_empty() => Err(format!(
            "{end} node {} exceeds num_nodes {num_nodes}",
            shown()
        )),
        _ if field.starts_with(b"-") => Err(format!("negative {end} node {}", shown())),
        _ => Err(format!("{end} node {:?} is not an integer", shown())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn format(num_nodes: usize) -> EdgeTextFormat {
        EdgeTextFormat {
            num_nodes,
            delimiter: None,
            skip_lines: 0,
        }
    }

    fn read(text: &str, format: &EdgeTextFormat) -> Result<(Vec<u32>, Vec<u32>), EdgeTextError> {
        read_edge_text(text.as_bytes(), format, |_| {})
    }

    fn malformed(text: &str, format: &EdgeTextFormat) -> Vec<String> {
        match read(text, format) {
            Err(EdgeTextError::Malformed(lines)) => lines,
            other => panic!("expected malformed lines, got {other:?}"),
        }
    }

    #[test]
    fn reads_each_separator_with_comments_and_extra_fields() {
        let want = (vec![0, 1, 2], vec![1, 2, 0]);
        for text in [
            "0\t1\n1\t2\t9\n2\t0\n",
            "0,1\r\n1, 2\r\n2,0,x",
            "# header\n\n0 1\n  1   2  # note\n2 0",
        ] {
            assert_eq!(read(text, &format(3)).unwrap(), want, "{text:?}");
        }
        assert_eq!(read("", &format(3)).unwrap(), (vec![], vec![]));
        assert_eq!(read("# only\n", &format(3)).unwrap(), (vec![], vec![]));
    }

    #[test]
    fn explicit_delimiter_and_skipped_lines() {
        let f = EdgeTextFormat {
            delimiter: Some(";".parse().unwrap()),
            skip_lines: 2,
            ..format(5)
        };
        assert_eq!(read("a\nb\n3;4\n", &f).unwrap(), (vec![3], vec![4]));
        let errors = malformed("a\nb\n3;4\n3;9\n", &f);
        assert_eq!(errors, ["destination node 9 exceeds num_nodes 5 at line 4"]);
        for (text, want) in [
            ("tab", Delimiter::Byte(b'\t')),
            ("\t", Delimiter::Byte(b'\t')),
            ("comma", Delimiter::Byte(b',')),
            (",", Delimiter::Byte(b',')),
            ("space", Delimiter::Whitespace),
            (" ", Delimiter::Whitespace),
        ] {
            assert_eq!(text.parse(), Ok(want));
        }
        for bad in ["", "::", "é", "\n", "#"] {
            assert!(bad.parse::<Delimiter>().is_err(), "{bad:?}");
        }
    }

    /// Every way of cutting the text into blocks and tasks gives the same
    /// edges and the same line numbers.
    #[test]
    fn cuts_do_not_change_the_result() {
        let mut text = String::from("src dst\n# comment\n\n");
        for i in 0..200u32 {
            text.push_str(&format!("{} {}\n", i % 7, (i * 3) % 7));
        }
        let f = EdgeTextFormat {
            skip_lines: 1,
            ..format(7)
        };
        let whole = read(&text, &f).unwrap();
        assert_eq!(whole.0.len(), 200);
        let bad = format!("{text}1 x\n1 8\n");
        for (block, task) in [(1, 1), (5, 3), (17, 4), (64, 64), (1000, 7)] {
            let cut = |t: &str| read_blocks(t.as_bytes(), &f, |_| {}, block, task);
            assert_eq!(cut(&text).unwrap(), whole, "block {block} task {task}");
            let Err(EdgeTextError::Malformed(errors)) = cut(&bad) else {
                panic!("bad lines accepted");
            };
            assert_eq!(
                errors,
                [
                    "destination node \"x\" is not an integer at line 204",
                    "destination node 8 exceeds num_nodes 7 at line 205"
                ]
            );
        }
    }

    #[test]
    fn names_each_kind_of_bad_id() {
        let errors = malformed(
            "0 1\n-1 2\n0\n99999999999999999999999 1\n1.5 0\n",
            &format(3),
        );
        assert_eq!(
            errors,
            [
                "negative source node -1 at line 2",
                "expected at least 2 fields in \"0\" at line 3",
                "source node 99999999999999999999999 exceeds num_nodes 3 at line 4",
                "source node \"1.5\" is not an integer at line 5",
            ]
        );
        assert_eq!(malformed(&"9 9\n".repeat(50), &format(3)).len(), 10);
    }
}
