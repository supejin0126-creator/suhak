mod ast;
mod codegen;
mod lexer;
mod opt;
mod parser;
mod pe;
mod ptx;
mod sema;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

const USAGE: &str = "usage:\n  suhak build <in.math> [-o <out.exe>]\n  suhak run <in.math>";

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn compile_file(path: &Path) -> Result<Vec<u8>, String> {
    let src =
        fs::read_to_string(path).map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    let ast = parser::parse(&src)?;
    let typed = sema::check(&ast)?;
    let optimized = opt::optimize(typed);
    codegen::compile(&optimized)
}

fn cmd_build(args: &[String]) -> Result<(), String> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "-o" {
            i += 1;
            if i >= args.len() || output.is_some() {
                return Err(USAGE.into());
            }
            output = Some(PathBuf::from(&args[i]));
        } else if args[i].starts_with('-') || input.is_some() {
            return Err(USAGE.into());
        } else {
            input = Some(PathBuf::from(&args[i]));
        }
        i += 1;
    }
    let in_path = input.ok_or_else(|| USAGE.to_string())?;
    let out_path = output.unwrap_or_else(|| in_path.with_extension("exe"));
    let exe = compile_file(&in_path)?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create '{}': {e}", parent.display()))?;
        }
    }
    fs::write(&out_path, exe)
        .map_err(|e| format!("failed to write '{}': {e}", out_path.display()))?;
    Ok(())
}

fn cmd_run(args: &[String]) -> Result<i32, String> {
    if args.len() != 1 || args[0].starts_with('-') {
        return Err(USAGE.into());
    }
    let in_path = Path::new(&args[0]);
    let exe = compile_file(in_path)?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let temp_path = env::temp_dir().join(format!("suhak_{}_{}.exe", std::process::id(), nanos));
    let guard = TempFile(temp_path);
    fs::write(&guard.0, exe)
        .map_err(|e| format!("failed to write temp exe '{}': {e}", guard.0.display()))?;
    let status = Command::new(&guard.0)
        .status()
        .map_err(|e| format!("failed to execute '{}': {e}", guard.0.display()))?;
    Ok(status.code().unwrap_or(1))
}

fn run_cli(args: &[String]) -> Result<i32, String> {
    match args.first().map(String::as_str) {
        Some("build") => {
            cmd_build(&args[1..])?;
            Ok(0)
        }
        Some("run") => cmd_run(&args[1..]),
        _ => Err(USAGE.into()),
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let code = match run_cli(&args) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("{err}");
            1
        }
    };
    std::process::exit(code);
}
