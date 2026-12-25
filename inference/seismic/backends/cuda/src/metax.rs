//! MetaX (MACA) formation of CUDA C++ sources through `cucc`, the CUDA
//! compatibility compiler. It replaces NVRTC and the driver's PTX JIT for
//! MetaX devices: the source is written to a temporary file, `cucc -x cu
//! -cubin` forms the device's CUBIN, and the CUBIN is loaded through the same
//! CUDA driver ABI the rest of the backend uses.
//!
//! The compiler's flags mirror NVRTC's formation: C++17, no contraction, no
//! flush-to-zero, precise division and square root. `SEISMIC_METAX` selects
//! the prelude's MACA-compatible helper implementations.

use seismic_native_target::{NativeCompilationError, ProgramEntry, ProgramSource};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

const DEFAULT_CUCC: &str = "/opt/maca/tools/cu-bridge/bin/cucc";
const DEFAULT_MACA_PATH: &str = "/opt/maca";
const DEFAULT_CUDA_COMPAT: &str = "/opt/cuda-compat";

static NEXT_TEMPORARY: AtomicU64 = AtomicU64::new(1);
static VERSION: OnceLock<String> = OnceLock::new();

fn cucc() -> PathBuf {
    std::env::var_os("SEISMIC_METAX_CUCC")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_CUCC))
}

fn bridge_directory() -> PathBuf {
    if let Some(dir) = std::env::var_os("SEISMIC_METAX_CU_BRIDGE") {
        return PathBuf::from(dir);
    }
    PathBuf::from("/opt/maca/tools/cu-bridge")
}

fn maca_path() -> PathBuf {
    std::env::var_os("SEISMIC_METAX_MACA_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_MACA_PATH))
}

fn cuda_compat_path() -> PathBuf {
    std::env::var_os("SEISMIC_METAX_CUDA_COMPAT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_CUDA_COMPAT))
}

/// Whether a MetaX compiler is present (the executable exists).
pub(crate) fn available() -> bool {
    cucc().is_file()
}

/// The compiler's release, for the toolchain identity and artifact keys.
pub(crate) fn compiler_version() -> String {
    VERSION
        .get_or_init(|| {
            let output = Command::new(cucc()).arg("--version").output();
            match output {
                Ok(output) => {
                    let text = format!(
                        "{}{}",
                        String::from_utf8_lossy(&output.stdout),
                        String::from_utf8_lossy(&output.stderr)
                    );
                    let line = text
                        .lines()
                        .map(str::trim)
                        .find(|line| !line.is_empty())
                        .unwrap_or("cucc");
                    line.to_owned()
                }
                Err(_) => "cucc unavailable".to_owned(),
            }
        })
        .clone()
}

/// What one `cucc` invocation formed: its CUBIN and the lowered symbol name
/// of each requested entry.
pub(crate) struct CompiledCubin {
    pub image: Vec<u8>,
    pub lowered_names: Vec<String>,
}

struct TemporaryDirectory {
    path: PathBuf,
}

impl TemporaryDirectory {
    fn new() -> Result<Self, NativeCompilationError> {
        let sequence = NEXT_TEMPORARY.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "seismic-metax-{}-{sequence}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).map_err(|error| {
            NativeCompilationError::ToolchainUnavailable(
                seismic_native_target::ToolchainUnavailable::Unlocated {
                    reason: format!(
                        "cannot create MetaX compilation directory {}: {error}",
                        path.display()
                    ),
                },
            )
        })?;
        Ok(Self { path })
    }
}

impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// A symbol in a CUBIN's ELF symbol table, as `nm --format=posix` reports it.
struct Symbol {
    name: String,
    type_: String,
    value: String,
    size: String,
}

fn run_nm(cubin: &Path, demangle: bool, arguments: &[&str]) -> Result<String, NativeCompilationError> {
    let mut command = Command::new("nm");
    command.arg("--defined-only").arg("--format=posix");
    if demangle {
        command.arg("-C");
    }
    command.args(arguments).arg(cubin);
    let output = command.output().map_err(|error| {
        NativeCompilationError::ToolchainFailure(format!(
            "cannot run nm to read CUBIN symbols of {}: {error}",
            cubin.display()
        ))
    })?;
    if !output.status.success() {
        return Err(NativeCompilationError::ToolchainFailure(format!(
            "nm failed on {}: {}",
            cubin.display(),
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn parse_symbols(text: &str) -> Vec<Symbol> {
    text.lines()
        .filter_map(|line| {
            let fields = line.split_whitespace().collect::<Vec<_>>();
            if fields.len() < 2 {
                return None;
            }
            // POSIX `nm --format=posix` lines are `name type value size`; a
            // demangled C++ name can hold spaces, so the last three fields
            // are read from the right.
            let tail = fields.len().saturating_sub(3);
            let name = fields[..tail].join(" ");
            let type_ = fields[tail].to_owned();
            let value = fields.get(tail + 1).map(|v| (*v).to_owned()).unwrap_or_default();
            let size = fields.get(tail + 2).map(|v| (*v).to_owned()).unwrap_or_default();
            Some(Symbol {
                name,
                type_,
                value,
                size,
            })
        })
        .collect()
}

/// Remove whitespace and integer-literal suffixes (`u`, `l`, `ul`, `ull`) so
/// a template expression `f<4, 8>` matches the demangled `f<4u, 8u>`.
fn normalize_template_text(text: &str) -> String {
    let mut normalized = String::with_capacity(text.len());
    let mut characters = text.chars().peekable();
    while let Some(character) = characters.next() {
        if character.is_ascii_whitespace() {
            continue;
        }
        normalized.push(character);
        if character.is_ascii_digit() {
            while matches!(characters.peek(), Some('u' | 'U' | 'l' | 'L')) {
                characters.next();
            }
        }
    }
    normalized
}

/// Resolve each entry expression to the lowered symbol name `cuModuleGetFunction`
/// reads. Plain `extern "C"` entries name themselves; a template expression
/// `kernel<1, 2>` is matched to the one symbol whose demangled name holds it.
fn lowered_names(cubin: &Path, entries: &[ProgramEntry]) -> Result<Vec<String>, NativeCompilationError> {
    let mangled = parse_symbols(&run_nm(cubin, false, &[])?);
    let demangled = parse_symbols(&run_nm(cubin, true, &[])?);
    let is_function = |symbol: &Symbol| {
        matches!(symbol.type_.as_str(), "T" | "W")
            && !symbol.name.ends_with(".kd")
            && !symbol.name.starts_with("llvm.")
    };
    let mut resolved = Vec::with_capacity(entries.len());
    for entry in entries {
        let expression = &entry.symbol;
        if !expression.contains('<') {
            let found = mangled.iter().any(|symbol| {
                symbol.name == *expression && matches!(symbol.type_.as_str(), "T" | "W")
            });
            if found {
                resolved.push(expression.clone());
                continue;
            }
        }
        let needle = format!("{}(", normalize_template_text(expression));
        let mut match_name = None;
        for (mangled_symbol, demangled_symbol) in mangled.iter().zip(demangled.iter()) {
            if !is_function(mangled_symbol) {
                continue;
            }
            if normalize_template_text(&demangled_symbol.name).contains(&needle) {
                match_name = Some(mangled_symbol.name.clone());
                break;
            }
        }
        match match_name {
            Some(name) => resolved.push(name),
            None => {
                let available = mangled
                    .iter()
                    .filter(|symbol| is_function(symbol))
                    .map(|symbol| symbol.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(NativeCompilationError::MalformedToolchainOutput(format!(
                    "MetaX CUBIN holds no entry `{expression}` (symbols: {available})"
                )));
            }
        }
    }
    Ok(resolved)
}

/// Compile `source` with `cucc` into a CUBIN for the device's architecture.
pub(crate) fn compile(source: &ProgramSource) -> Result<CompiledCubin, NativeCompilationError> {
    let directory = TemporaryDirectory::new()?;
    let stem = source
        .entries
        .first()
        .map(|entry| {
            entry
                .symbol
                .chars()
                .map(|character| {
                    if character.is_ascii_alphanumeric() || character == '_' {
                        character
                    } else {
                        '_'
                    }
                })
                .collect::<String>()
        })
        .unwrap_or_else(|| "program".to_owned());
    let source_path = directory.path.join(format!("{stem}.cu"));
    let cubin_path = directory.path.join(format!("{stem}.cubin"));
    // NVRTC instantiates a template named by a name expression; cucc has no
    // such expression, so the requested specializations are instantiated
    // explicitly after the source.
    let mut text = source.text.clone();
    if text.contains("SEISMIC_KERNEL_PARAMS") {
        for entry in &source.entries {
            if entry.symbol.contains('<') && entry.symbol.ends_with('>') {
                text.push_str(&format!(
                    "\ntemplate __global__ void {}(SEISMIC_KERNEL_PARAMS);\n",
                    entry.symbol
                ));
            }
        }
    }
    std::fs::write(&source_path, &text).map_err(|error| {
        NativeCompilationError::ToolchainUnavailable(
            seismic_native_target::ToolchainUnavailable::Unusable {
                library: "cucc".into(),
                path: source_path.clone(),
                reason: format!("cannot write MetaX source {}: {error}", source_path.display()),
            },
        )
    })?;

    let bridge = bridge_directory();
    let compat = cuda_compat_path();
    let include = format!(
        "{}:{}",
        bridge.join("include").display(),
        compat.join("include").display()
    );
    let mut command = Command::new(cucc());
    command
        .arg("-x")
        .arg("cu")
        .arg(format!("--maca-path={}", maca_path().display()))
        .arg("-std=c++17")
        .arg("--fmad=false")
        .arg("--ftz=false")
        .arg("--prec-div=true")
        .arg("--prec-sqrt=true")
        .arg("--generate-line-info")
        .arg("-imacros")
        .arg(bridge.join("include").join("__macro_mxcc.h"))
        .arg("-I")
        .arg(bridge.join("include"))
        .arg("-I")
        .arg(compat.join("include"))
        .arg("-cubin")
        .arg(&source_path)
        .arg("-o")
        .arg(&cubin_path);
    command.env("MACA_PATH", maca_path());
    command.env("CUCC_PATH", &bridge);
    command.env("CUDA_PATH", &compat);
    command.env("C_INCLUDE_PATH", &include);
    command.env("CPLUS_INCLUDE_PATH", &include);
    let path = std::env::var_os("PATH").unwrap_or_default();
    let mut search = std::ffi::OsString::new();
    search.push(compat.join("bin"));
    search.push(":");
    search.push(bridge.join("bin"));
    search.push(":");
    search.push(path);
    command.env("PATH", search);

    let output = command.output().map_err(|error| {
        NativeCompilationError::ToolchainUnavailable(
            seismic_native_target::ToolchainUnavailable::Unusable {
                library: "cucc".into(),
                path: cucc(),
                reason: format!("cannot invoke MetaX compiler {}: {error}", cucc().display()),
            },
        )
    })?;
    if !output.status.success() {
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stderr),
            String::from_utf8_lossy(&output.stdout)
        );
        return Err(NativeCompilationError::ToolchainFailure(format!(
            "cucc failed on {}:\n{}",
            source_path.display(),
            text.trim()
        )));
    }
    let image = std::fs::read(&cubin_path).map_err(|error| {
        NativeCompilationError::MalformedToolchainOutput(format!(
            "cucc produced no CUBIN at {}: {error}",
            cubin_path.display()
        ))
    })?;
    let lowered_names = lowered_names(&cubin_path, &source.entries)?;
    Ok(CompiledCubin {
        image,
        lowered_names,
    })
}