# suhak — 수학 속도만 빠른 컴파일 언어

[English](README.md)

**수학은 빠르게, 나머지는 일부러 느리게.** `.math` 소스를 Windows x86-64 `.exe`로 바로 컴파일합니다. AVX2+FMA3와 스레드 풀을 쓰고, NVIDIA GPU가 있으면 GPU도 씁니다.

![플랫폼: Windows x86-64](https://img.shields.io/badge/platform-Windows%20x86--64-blue)
![Rust로 작성](https://img.shields.io/badge/written%20in-Rust-orange)
![크레이트 의존성 0개](https://img.shields.io/badge/crate%20dependencies-0-brightgreen)

```text
// 표본 400만 개로 원주율 추정 (몬테카를로)
let n = 4000000
let u = rand32(n, 101)
let v = rand32(n, 202)
let hits = 0.0
for i in 0..n {
    hits = hits + max(0.0, 1.0 - floor(u[i] * u[i] + v[i] * v[i]))
}
print(4.0 * hits / n)
```

평범한 스칼라 반복문처럼 쓰면, 컴파일러가 GPU에서도 실행할 수 있는 벡터 연산으로 바꿉니다.

> 문자열, `print`, 수학이 아닌 함수는 보정된 대기 시간을 넣어 **의도적으로 느리게** 만들었습니다(Python 3.11의 약 1/5 속도 목표). 텍스트 처리용으로는 쓰지 마세요.

## 빠른 시작

Windows x86-64, AVX2·FMA3를 지원하는 CPU, Rust가 필요합니다. NVIDIA GPU는 선택 사항이며, `nvcuda.dll`이 없으면 CPU로 계산합니다.

```powershell
git clone https://github.com/supejin0126-creator/suhak
cd suhak
cargo build --release
.\target\release\suhak.exe run examples\montecarlo.math
```

원주율 추정값, 유러피언 콜옵션 가격, 각각의 소요 시간이 출력됩니다.

직접 `hello.math`를 만들어 실행할 수도 있습니다.

```text
let n = 100
let v = vec(n)
for i in 0..n { v[i] = (i + 1) * (i + 1) }
print(sum(v))   // 제곱합: 338350
```

```powershell
.\target\release\suhak.exe run hello.math
```

## 특징

- **외부 도구 없음:** Rust `std`만으로 PE32+ 실행 파일과 PTX를 직접 생성합니다. LLVM, 어셈블러, 링커, CUDA SDK가 필요 없습니다.
- **자동 벡터화와 루프 병합:** 순수 수학 `for` 루프를 4배 언롤한 AVX2+FMA3 코드나 CUDA 커널로 바꾸고, 인접한 호환 루프를 합칩니다.
- **자동 실행 계층 선택:** 크기에 따라 CPU 단일 스레드, CPU 멀티스레드, GPU 중 하나를 고릅니다. 기준값은 Ryzen 7 8845HS + RTX 4060 Laptop에 맞췄습니다. `--trace-tier`로 확인할 수 있습니다.
- **Tensor Core 행렬곱:** `matmul32`는 기본 TF32, `--fp16-tc`는 FP16, `--strict-fp32`는 IEEE FP32를 씁니다.
- **자동 메모리 해제:** 문자열과 벡터(VRAM 포함)는 참조 카운트로 관리됩니다.

## 벤치마크

작성자가 Ryzen 7 8845HS + RTX 4060 Laptop GPU에서 NumPy 2.4.6, `rustc -O3`(native), Python 3.11과 비교해 측정했습니다. `python bench\compare.py`로 재현할 수 있습니다(NumPy 필요).

**주의:** 아래 수학 작업은 크기가 커서 `suhak`은 **GPU**를, NumPy·Rust·Python은 **CPU**를 씁니다. Rust 비교 코드는 직접 작성한 단순 반복문입니다. 같은 하드웨어에서 컴파일러 성능을 비교한 값이 아닙니다. 행렬곱 세 항목은 NumPy가 더 빠릅니다.

| 작업 | `suhak` | NumPy | `rustc -O3` | Python |
| --- | ---: | ---: | ---: | ---: |
| AXPY + 내적, FP64 (2M x 50) | **4.663 ms** | 260.163 ms | 144.654 ms | 11483.0 ms (추정) |
| AXPY + 내적, FP32 (4M x 50) | **5.456 ms** | 276.238 ms | 234.566 ms | — |
| tanh + FMA + 합산 병합 (2M x 25) | **23.936 ms** | 880.191 ms | 411.705 ms | — |
| 행렬곱 512² FP64 (x5) | 11.917 ms | **7.391 ms** | 98.535 ms | 55455.9 ms (추정) |
| 행렬곱 512² FP32 (x5) | 15.248 ms | **4.230 ms** | 95.482 ms | — |
| 행렬곱 1024² FP64 (x3) | 49.121 ms | **29.484 ms** | 459.961 ms | — |
| `matmul_into` 1024² FP32 (x10), FP16 모드 | **1.235 ms** | 53.462 ms | 1271.187 ms | — |
| `matmul_into` 1024² FP32 (x10), TF32 / strict | **2.226 / 25.679 ms** | 53.462 ms | — | — |
| `matmul_into` 2048² FP32 (x5), TF32 / FP16 / strict | **8.596** / 15.909 / 79.826 ms | 171.154 ms | — | — |
| 문자열 연결 + 비교 + 길이 10만 회 | 56.57 ms | — | — | **11.30 ms** |

TF32와 FP16은 정밀도를 낮추고 속도를 얻습니다. IEEE FP32가 필요하면 `--strict-fp32` 결과를 보세요.

## 예제

| 파일 | 내용 |
| --- | --- |
| [`montecarlo.math`](examples/montecarlo.math) | 표본 400만 개로 원주율 추정, 블랙-숄즈 옵션 가격 |
| [`mlp.math`](examples/mlp.math) | 2층 신경망 40 에폭 학습 |
| [`matmul.math`](examples/matmul.math) | FP64·FP32 행렬곱 |
| [`nbody.math`](examples/nbody.math) | 128체 Velocity-Verlet 시뮬레이션 |
| [`heat2d.math`](examples/heat2d.math) | 조기 종료가 있는 2차원 열 스텐실 |
| [`bench_math_vs_nonmath.math`](examples/bench_math_vs_nonmath.math) | 빠른 수학과 느린 문자열 비교 |

## 명령어

```text
suhak check <in.math>
suhak build <in.math> [-o <out.exe>] [--dump-ir] [--dump-ptx] [--trace-tier] [--strict-fp32 | --fp16-tc]
suhak run   <in.math> [--dump-ir] [--dump-ptx] [--trace-tier] [--strict-fp32 | --fp16-tc]
```

`check`는 구문과 타입만 검사하며 여러 오류를 한 번에 보고합니다. 진단 메시지는 `stderr`로 출력됩니다.

## 언어 문법

- **리터럴과 주석:** `//` 주석, 숫자(`f64`), 문자열(`\n`, `\t`, `\"`, `\\` 지원)
- **문장:** `let x = expr`, `x = expr`, `v[i] = expr`, `for i in start..end {}`, `while cond {}`, `if cond {} else {}`, `break`, `continue`, `fn name(p1, ...) {}`, `return [expr]`
- **연산자:** `+ - * /`, `%`(IEEE `fmod`), 단항 `-`, `!`, `< <= > >= == !=`, 단축 평가 `&&` `||`. 비교 결과는 `1` 또는 `0`이며, `0`과 `NaN`은 거짓입니다.
- **FP64:** `vec(n[, init])`, `matmul(a, b, m, k, n)` / `matmul(a, b, n)`, `rand([n[, seed]])`, `randn([n[, seed]])`
- **FP32:** `vec32(n[, init])`, `matmul32(a, b, m, k, n)` / `matmul32(a, b, n)`, `rand32(n[, seed])`, `randn32(n[, seed])`
- **공통:** `matmul_into(c, a, b, m, k, n[, beta])` / `matmul_into(c, a, b, n)`, `transpose(a, rows, cols)`, `argmax`, `sqrt`, `abs`, `min`, `max`, `sin`, `cos`, `exp`, `log`, `pow`, `tanh`, `floor`, `fma`, `dot`, `sum`, `len`, `clock`, `print`

## 내부 구조

```text
lexer → parser → sema → opt → codegen (+ ptx) → pe → .exe
```

| 구성 | 역할 |
| --- | --- |
| `lexer.rs`, `parser.rs`, `sema.rs` | 오류 복구, 타입 검사, 함수 특수화 |
| `opt.rs` | 인라이닝, 상수 접기, FMA 축약, 벡터화, 루프 병합 |
| `codegen/` | x86-64 기계어, 스레드 풀, 메모리 관리 |
| `ptx.rs` | CUDA 커널. 실행 중 `nvcuda.dll`을 불러오고 VRAM을 관리 |
| `pe.rs` | PE32+ 파일 작성 |

## 개발

```powershell
cargo test --release --all-targets
```

버그 제보와 PR을 환영합니다. 다른 하드웨어에서의 벤치마크 결과는 특히 도움이 됩니다.

## 라이선스

[GNU General Public License v3.0](LICENSE) 라이선스를 따릅니다.

---

이 실험이 흥미로웠다면 스타를 눌러 주세요.
