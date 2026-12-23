use aethergraph_core::{
    Delimiter, EdgeTextFormat, Graph, graph_info, load_graph, read_edge_text, save_graph,
    save_graph_compressed,
};
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use indicatif::{ProgressBar, ProgressStyle};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use tracing::{debug, trace};
use tracing_subscriber::{EnvFilter, fmt, layer::SubscriberExt, util::SubscriberInitExt};

#[derive(Parser)]
#[command(name = "aethergraph")]
struct Cli {
    /// Enable verbose logging (use -v, -vv, or -vvv for more detail)
    #[arg(short, long, action = clap::ArgAction::Count, global = true)]
    verbose: u8,

    /// Suppress all non-error output
    #[arg(short, long, global = true)]
    quiet: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Convert an edge list file to AetherGraph binary format
    Convert {
        /// Input edge list file (TSV or CSV format: "source dest" or "source,dest")
        #[arg(short, long)]
        input: PathBuf,

        /// Output binary graph file
        #[arg(short, long)]
        output: PathBuf,

        /// Number of nodes in the graph (required)
        #[arg(short, long)]
        num_nodes: usize,

        /// Column separator: tab, comma, space or any single character
        /// (default: detected from the first data line)
        #[arg(short, long)]
        delimiter: Option<Delimiter>,

        /// Skip first N lines (for headers)
        #[arg(long, default_value = "0")]
        skip_lines: usize,

        /// Write the succinct-coded format (Elias-Fano offsets,
        /// StreamVByte edges) instead of flat arrays: smallest when each
        /// node's edges are listed in ascending order, and loaded into
        /// owned storage rather than mmap
        #[arg(long)]
        compressed: bool,
    },

    /// Display information about a binary graph file
    Info {
        /// Binary graph file to inspect
        path: PathBuf,
    },

    /// Display detailed statistics about a binary graph file
    Stats {
        /// Binary graph file to analyze
        path: PathBuf,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if !cli.quiet {
        print_splash();
    }

    // Initialize logging based on verbosity
    init_logging(cli.verbose, cli.quiet);

    let report = match cli.command {
        Commands::Convert {
            input,
            output,
            num_nodes,
            delimiter,
            skip_lines,
            compressed,
        } => {
            let format = EdgeTextFormat {
                num_nodes,
                delimiter,
                skip_lines,
            };
            convert_edge_list(&input, &output, &format, compressed)?
        }

        Commands::Info { path } => info_report(&path)?,

        Commands::Stats { path } => stats_report(&path)?,
    };
    // Results are the command's output, not log lines: they do not depend
    // on verbosity.
    if !cli.quiet {
        println!("{report}");
    }
    Ok(())
}

fn print_splash() {
    println!(); // Add breathing room before splash
    print!(
        r#"
█████╗ ███████╗████████╗██╗  ██╗███████╗██████╗  ██████╗ ██████╗  █████╗ ██████╗ ██╗  ██╗
██╔══██╗██╔════╝╚══██╔══╝██║  ██║██╔════╝██╔══██╗██╔════╝ ██╔══██╗██╔══██╗██╔══██╗██║  ██║
███████║█████╗     ██║   ███████║█████╗  ██████╔╝██║  ███╗██████╔╝███████║██████╔╝███████║
██╔══██║██╔══╝     ██║   ██╔══██║██╔══╝  ██╔══██╗██║   ██║██╔══██╗██╔══██║██╔═══╝ ██╔══██║
██║  ██║███████╗   ██║   ██║  ██║███████╗██║  ██║╚██████╔╝██║  ██║██║  ██║██║     ██║  ██║
╚═╝  ╚═╝╚══════╝   ╚═╝   ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝ ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝     ╚═╝  ╚═╝

   High-Performance Async Neighborhood Sampling for Billions-Scale GNNs

"#
    );
    let _ = std::io::stdout().flush();
}

fn init_logging(verbose: u8, quiet: bool) {
    // Determine log level based on flags
    let level = if quiet {
        "error"
    } else {
        match verbose {
            0 => "warn",  // Default: only warnings and errors
            1 => "info",  // -v: info level
            2 => "debug", // -vv: debug level
            _ => "trace", // -vvv: trace level
        }
    };

    // Allow override via RUST_LOG environment variable
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(level));

    // Set up compact logging format for HPC use
    tracing_subscriber::registry()
        .with(filter)
        .with(
            fmt::layer()
                .compact()
                .with_target(false)
                .with_thread_ids(false)
                .without_time(),
        )
        .init();
}

/// Node, edge and degree lines shared by every report.
fn shape_lines(num_nodes: usize, num_edges: usize) -> String {
    let mut out = format!("  Nodes: {num_nodes}\n  Edges: {num_edges}\n");
    if num_nodes > 0 {
        let avg = num_edges as f64 / num_nodes as f64;
        out += &format!("  Avg degree: {avg:.2}\n");
    }
    out
}

fn file_megabytes(path: &Path) -> Result<f64> {
    Ok(std::fs::metadata(path)?.len() as f64 / 1_000_000.0)
}

fn convert_edge_list(
    input: &Path,
    output: &Path,
    format: &EdgeTextFormat,
    compressed: bool,
) -> Result<String> {
    debug!(
        "Converting {} to {}: {} nodes",
        input.display(),
        output.display(),
        format.num_nodes
    );
    let file = File::open(input).context("failed to open input file")?;

    // Set up progress bar only if not quiet
    let pb = if tracing::level_enabled!(tracing::Level::INFO) {
        let pb = ProgressBar::new_spinner();
        pb.set_style(
            ProgressStyle::default_spinner()
                .template("{spinner:.green} [{elapsed_precise}] {msg}")
                .expect("valid progress bar template"),
        );
        Some(pb)
    } else {
        None
    };
    let (src, dst) = read_edge_text(file, format, |edges| {
        if let Some(pb) = &pb {
            pb.set_message(format!("Read {edges} edges"));
        }
        trace!("Read {edges} edges");
    })?;
    if let Some(pb) = pb {
        pb.finish_with_message(format!("Read {} edges total", src.len()));
    }

    debug!("Building CSR graph structure");
    let graph = Graph::from_src_dst(format.num_nodes, &src, &dst, None)
        .context("failed to build CSR graph")?;
    drop((src, dst));

    debug!("Writing binary file");
    if compressed {
        save_graph_compressed(&graph, output).context("failed to save graph")?;
    } else {
        save_graph(&graph, output).context("failed to save graph")?;
    }

    Ok(format!(
        "Conversion complete\n{}  File size: {:.2} MB",
        shape_lines(graph.num_nodes(), graph.num_edges()),
        file_megabytes(output)?
    ))
}

fn info_report(path: &Path) -> Result<String> {
    let info = graph_info(path).context("failed to read graph header")?;
    Ok(format!(
        "Graph Information:\n{}  Has weights: {}\n  Has timestamps: {}\n  Compressed: {}\n  \
         File size: {:.2} MB",
        shape_lines(info.num_nodes, info.num_edges),
        info.has_weights,
        info.has_timestamps,
        info.compressed,
        file_megabytes(path)?
    ))
}

/// Degree → node count, exact.
///
/// Small degrees count into a dense array; the rest go to a map. Distinct
/// degrees number at most about sqrt(2E) (their sum is bounded by E), so
/// the map stays small even for a hub of degree 10^9, where a dense
/// `max_degree + 1` table would take gigabytes.
struct DegreeHistogram {
    dense: Vec<u64>,
    sparse: BTreeMap<u64, u64>,
}

impl DegreeHistogram {
    const DENSE_DEGREES: usize = 1 << 16;

    fn new() -> Self {
        Self {
            dense: vec![0; Self::DENSE_DEGREES],
            sparse: BTreeMap::new(),
        }
    }

    fn add(&mut self, degree: u64) {
        match self.dense.get_mut(degree as usize) {
            Some(count) => *count += 1,
            None => *self.sparse.entry(degree).or_default() += 1,
        }
    }

    /// `(degree, count)` in ascending degree order.
    fn iter(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.dense
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c > 0)
            .map(|(d, &c)| (d as u64, c))
            .chain(self.sparse.iter().map(|(&d, &c)| (d, c)))
    }
}

fn stats_report(path: &Path) -> Result<String> {
    debug!("Loading graph from {}", path.display());

    let graph = load_graph(path).context("failed to load graph")?;
    let stats = graph.stats();
    let megabytes = file_megabytes(path)?;

    let mut out = format!(
        "Graph Statistics:\n{}  Max degree: {}\n  Has weights: {}\n\n\
         File Information:\n  Size: {megabytes:.2} MB\n",
        shape_lines(stats.num_nodes, stats.num_edges),
        stats.max_degree,
        stats.has_weights,
    );
    for (what, count) in [("node", stats.num_nodes), ("edge", stats.num_edges)] {
        if count > 0 {
            let bytes = megabytes * 1_000_000.0 / count as f64;
            out += &format!("  Bytes per {what}: {bytes:.2}\n");
        }
    }

    // Calculate degree distribution stats
    debug!("Analyzing degree distribution");
    let pb = if tracing::level_enabled!(tracing::Level::INFO) {
        let pb = ProgressBar::new(stats.num_nodes as u64);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("[{bar:40.cyan/blue}] {pos}/{len} nodes")
                .expect("valid progress bar template")
                .progress_chars("=>-"),
        );
        Some(pb)
    } else {
        None
    };

    // `load_graph` proves offsets monotone, so each window is a degree.
    let mut histogram = DegreeHistogram::new();
    for (node, w) in graph.offsets().windows(2).enumerate() {
        histogram.add(w[1] - w[0]);
        if node % (1 << 20) == 0
            && let Some(pb) = &pb
        {
            pb.set_position(node as u64);
        }
    }
    if let Some(pb) = pb {
        pb.finish();
    }

    // Find some interesting degree percentiles
    let n = stats.num_nodes as u64;
    let targets = [n / 2, (n * 9) / 10, (n * 99) / 100];
    let mut percentiles = [None; 3];
    let mut cumulative = 0u64;
    for (degree, count) in histogram.iter() {
        cumulative += count;
        for (slot, &target) in percentiles.iter_mut().zip(&targets) {
            if slot.is_none() && cumulative >= target {
                *slot = Some(degree);
            }
        }
    }

    out += "\nDegree Distribution:";
    for (percent, degree) in [50, 90, 99].iter().zip(percentiles) {
        out += &format!("\n  {percent}th percentile: {}", degree.unwrap_or(0));
    }
    let isolated_nodes = histogram.dense[0];
    if isolated_nodes > 0 {
        out += &format!(
            "\n  Isolated nodes (degree 0): {isolated_nodes} ({:.2}%)",
            100.0 * isolated_nodes as f64 / stats.num_nodes as f64
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splash_follows_parsed_quiet_flag() {
        let cli = Cli::try_parse_from(["aethergraph", "-vq", "info", "g.bin"]).unwrap();
        assert!(cli.quiet);
        assert_eq!(cli.verbose, 1);
    }

    #[test]
    fn delimiter_accepts_names_and_literals() {
        for (arg, want) in [
            ("tab", Delimiter::Byte(b'\t')),
            ("\t", Delimiter::Byte(b'\t')),
            ("comma", Delimiter::Byte(b',')),
            ("space", Delimiter::Whitespace),
            (";", Delimiter::Byte(b';')),
        ] {
            let cli = Cli::try_parse_from([
                "aethergraph",
                "convert",
                "-i",
                "in",
                "-o",
                "out",
                "-n",
                "3",
                "-d",
                arg,
            ])
            .unwrap();
            let Commands::Convert { delimiter, .. } = cli.command else {
                panic!("expected convert");
            };
            assert!(delimiter == Some(want), "argument {arg:?}");
        }
    }

    #[test]
    fn histogram_is_exact_past_the_dense_range() {
        let mut h = DegreeHistogram::new();
        for d in [0, 3, 3, 1_000_000_000, 70_000] {
            h.add(d);
        }
        let got: Vec<(u64, u64)> = h.iter().collect();
        assert_eq!(got, vec![(0, 1), (3, 2), (70_000, 1), (1_000_000_000, 1)]);
    }

    /// An empty directory for one test.
    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("aethergraph-cli-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn format(num_nodes: usize) -> EdgeTextFormat {
        EdgeTextFormat {
            num_nodes,
            delimiter: None,
            skip_lines: 0,
        }
    }

    #[test]
    fn convert_reports_out_of_range_edges() {
        let dir = scratch("bad-edge");
        let input = dir.join("edges.tsv");
        std::fs::write(&input, "0\t1\n0\t10\n").unwrap();
        let output = dir.join("g.bin");
        let err = convert_edge_list(&input, &output, &format(3), false).unwrap_err();
        assert_eq!(
            format!("{err:#}"),
            "destination node 10 exceeds num_nodes 3 at line 2"
        );
        assert!(!output.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Every command returns its results as its output.
    #[test]
    fn reports_carry_the_results() {
        let dir = scratch("reports");
        let input = dir.join("edges.tsv");
        std::fs::write(&input, "0\t1\n0\t2\n1\t2\n").unwrap();
        for compressed in [false, true] {
            let output = dir.join("g.bin");
            let converted = convert_edge_list(&input, &output, &format(4), compressed).unwrap();
            for report in [
                converted,
                info_report(&output).unwrap(),
                stats_report(&output).unwrap(),
            ] {
                for line in ["Nodes: 4", "Edges: 3", "Avg degree: 0.75"] {
                    assert!(report.contains(line), "no {line:?} in {report}");
                }
            }
            let info = info_report(&output).unwrap();
            assert!(
                info.contains(&format!("Compressed: {compressed}")),
                "{info}"
            );
            let stats = stats_report(&output).unwrap();
            for line in [
                "Max degree: 2",
                "99th percentile: 1",
                "Isolated nodes (degree 0): 2",
            ] {
                assert!(stats.contains(line), "no {line:?} in {stats}");
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
