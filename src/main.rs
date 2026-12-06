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

use crate::ast::{CompileOptions, Matmul32Mode};

const USAGE: &str = "usage:\n  suhak check <in.math>\n  suhak build <in.math> [-o <out.exe>] [--dump-ir] [--dump-ptx] [--trace-tier] [--fp16-tc | --strict-fp32]\n  suhak run <in.math> [--dump-ir] [--dump-ptx] [--trace-tier] [--fp16-tc | --strict-fp32]";

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[derive(Default)]
struct ParsedArgs {
    input: PathBuf,
    output: Option<PathBuf>,
    dump_ir: bool,
    dump_ptx: bool,
    opts: CompileOptions,
}

fn parse_args(args: &[String], allow_output: bool) -> Result<ParsedArgs, String> {
    let mut parsed = ParsedArgs::default();
    let mut has_input = false;
    let mut saw_fp16 = false;
    let mut saw_strict = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" if allow_output => {
                i += 1;
                if i >= args.len() || parsed.output.is_some() {
                    return Err(USAGE.into());
                }
                parsed.output = Some(PathBuf::from(&args[i]));
            }
            "--dump-ir" => parsed.dump_ir = true,
            "--dump-ptx" => parsed.dump_ptx = true,
            "--trace-tier" => parsed.opts.trace_tier = true,
            "--fp16-tc" => saw_fp16 = true,
            "--strict-fp32" => saw_strict = true,
            s if s.starts_with('-') || has_input => return Err(USAGE.into()),
            s => {
                parsed.input = PathBuf::from(s);
                has_input = true;
            }
        }
        i += 1;
    }
    if !has_input {
        return Err(USAGE.into());
    }
    if saw_fp16 && saw_strict {
        return Err("cannot combine --fp16-tc and --strict-fp32".into());
    }
    parsed.opts.matmul32_mode = if saw_fp16 {
        Matmul32Mode::Fp16Wmma
    } else if saw_strict {
        Matmul32Mode::StrictFp32
    } else {
        Matmul32Mode::Tf32Wmma
    };
    Ok(parsed)
}

fn check_file(path: &Path) -> Result<ast::TypedProgram, String> {
    let src =
        fs::read_to_string(path).map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    let ast = parser::parse(&src)?;
    sema::check(&ast)
}

fn compile_file(parsed: &ParsedArgs) -> Result<Vec<u8>, String> {
    let typed = check_file(&parsed.input)?;
    let optimized = opt::optimize(typed);
    if parsed.dump_ir {
        eprint!("{}", ast::dump_ir(&optimized));
    }
    if parsed.dump_ptx {
        let ptx = codegen::dump_ptx(&optimized, parsed.opts);
        if ptx.ends_with('\n') {
            eprint!("{ptx}");
        } else if !ptx.is_empty() {
            eprintln!("{ptx}");
        }
    }
    codegen::compile(&optimized, parsed.opts)
}

fn cmd_check(args: &[String]) -> Result<(), String> {
    if args.len() != 1 || args[0].starts_with('-') {
        return Err(USAGE.into());
    }
    check_file(Path::new(&args[0]))?;
    Ok(())
}

fn cmd_build(args: &[String]) -> Result<(), String> {
    let parsed = parse_args(args, true)?;
    let out_path = parsed
        .output
        .clone()
        .unwrap_or_else(|| parsed.input.with_extension("exe"));
    let exe = compile_file(&parsed)?;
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
    let parsed = parse_args(args, false)?;
    let exe = compile_file(&parsed)?;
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
        Some("check") => {
            cmd_check(&args[1..])?;
            Ok(0)
        }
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
