# RTX 4090에서 붙어 본 Python vs 현대 C#: CPU 파싱부터 트랜스포머 학습까지 89건 실측

[English](README.md) · [웹 아티클](https://hobby-programmer-5000.github.io/articles/python-vs-csharp-rtx4090/) · [89건 인터랙티브 뷰어](https://hobby-programmer-5000.github.io/py-vs-csharp-rtx4090/)

[how-fast-is-csharp](https://devmobasa.github.io/how-fast-is-csharp/)를 보다가 농담 반 진담 반으로 시작했습니다. .NET 11과 NativeAOT가 CPU 자료구조에서 C, C++, Rust와 맞붙을 정도라면, 파이토치(PyTorch)를 C#으로 다시 짜면 어떨까?

짧은 답은 "쓸데없는 짓"입니다. 파이토치는 이미 계산을 C++과 CUDA로 돌립니다.

진짜 궁금한 건 따로 있었습니다. 양쪽 다 실무에서 실제로 쓰는 도구를 꺼내 들었을 때 어디서 C#이 앞서고 어디서 Python이 앞서는지. 그래서 RunPod `RTX 4090` / `AMD EPYC 75F3` Pod를 잠시 빌려(임시 Pod 2대 합산 약 22분, 실비용 **약 $0.32**) **5개 트랙, 19개 종목, 총 89건**을 직접 측정했습니다. 모든 종목은 Python과 C#의 출력 체크섬을 대조했고, 원본 JSON은 [`results/`](results/)에 그대로 두었습니다.

순수 Python 루프로 행렬곱을 돌리는 억지 대결은 뺐고, C#한테 불리한 딥러닝 학습도 빼지 않았습니다. Python은 NumPy, Numba(`@njit`, `nogil`, `prange`), `orjson`, Triton, CuPy, ONNX Runtime GPU, `torch.compile`을 썼고, C#은 .NET 11 JIT·NativeAOT에서 평범한 표준 코드와 Span·SIMD 튜닝 코드(`Utf8JsonReader`, `GeneratedRegex`, `SearchValues<char>`, `TensorPrimitives`, `PriorityQueue`, `Channel<T>`), 그리고 ILGPU, `OnnxRuntime.Gpu`, TorchSharp까지 다 붙였습니다.

---

## 한눈에 보는 19개 종목 결과

19개 종목 가운데 **6개는 오차 2% 이내로 사실상 비겼고**(같은 NVIDIA 라이브러리 호출), 확실하게 갈린 13개 중 **C#이 7개, Python이 6개**를 가져갔습니다.

| 트랙 | 종목 | Python 최고 기록 | Py (ms) | C# 최고 기록 | C# (ms) | 결과 |
|---|---|---|---:|---|---:|---|
| **T1 CPU** | NDJSON 파싱·집계 (25만 줄) | `orjson` (Rust) | 269.84 | JIT `Utf8JsonReader` | 95.97 | **C# 2.81×** |
| **T1 CPU** | 정규식 로그 추출 (25만 줄) | stdlib `re` | 94.88 | JIT `GenRegex ZeroAlloc` | 17.02 | **C# 5.57×** |
| **T1 CPU** | RAG 코사인 Top-10 (20만×768, 32Q) | NumPy BLAS (14T) | 32.71 | JIT CacheBlocked SIMD | 38.06 | **Python 1.16×** |
| **T1 CPU** | 커스텀 토크나이저·어휘 집계 (475만 토큰) | `translate+split+Counter` | 780.50 | JIT `SearchValues+Span` | 247.16 | **C# 3.16×** |
| **T1 CPU** | CSR 다익스트라 최단경로 (15만 노드·90만 간선) | Numba `@njit` 힙 | 48.44 | JIT Custom StructHeap | 41.58 | **C# 1.17×** |
| **T1 CPU** | 멀티코어·비동기 파이프라인 (4,096 × 8 KB) | Numba `@njit prange` | 1.31 | NativeAOT `Parallel.For` | 1.41 | **Python 1.07×** *(1F 참고)* |
| **T2 GPU** | Black-Scholes (1,000만 건) | CuPy RawKernel | 0.30 | ILGPU O2+FastMath | 0.30 | **비김 (1.02×)** |
| **T2 GPU** | 4K 5×5 가우시안 Conv2D | CuPy RawKernel | 0.18 | ILGPU SharedMem Tiled | 0.33 | **Python 1.82×** |
| **T2 GPU** | GPU RAG 코사인 (20만×768, 32Q) | PyTorch cuBLAS | 0.79 | TorchSharp cuBLAS | 0.77 | **비김 (1.02×)** |
| **T3 GPU** | 초소형 GPU 연산 10,000회 (`N=1024`) | PyTorch CUDA Graph | 16.73 | ILGPU (1만 회 런치) | 25.84 | **Python 1.54×** |
| **T4 추론** | Vision CNN 순수 GPU (`B=1 × 100`) | ORT GPU IoBinding | 41.88 | ORT GPU IoBinding | 35.99 | **C# 1.16×** |
| **T4 추론** | Vision CNN 순수 GPU (`B=64 × 10`) | PyTorch `torch.compile` | 52.86 | ORT GPU IoBinding | 60.33 | **Python 1.14×** |
| **T4 추론** | 6층 Transformer 순수 GPU (`B=32 × 20`) | ORT GPU IoBinding | 49.86 | ORT GPU IoBinding | 49.48 | **비김 (1.01×)** |
| **T4 추론** | E2E 서빙, 256장 (1스레드) | NumPy + ORT GPU | 311.74 | `ArrayPool` + ORT GPU | 129.26 | **C# 2.41×** |
| **T4 추론** | E2E 서빙, 256장 (8스레드) | NumPy + ORT GPU | 128.84 | `Parallel` + ORT GPU | 40.13 | **C# 3.21×** |
| **T5 학습** | ConvNet + CPU DataLoader (엄격 FP32) | PyTorch Eager (4W) | 748.22 | TorchSharp Eager (Par) | 744.48 | **비김 (1.01×)** |
| **T5 학습** | 6층 Mini-GPT (엄격 FP32) | PyTorch Eager | 1238.69 | TorchSharp Eager | 1251.23 | **비김 (1.01×)** |
| **T5 학습** | ConvNet + DataLoader (풀파워) | PyTorch `compile`+BF16 | 566.90 | TorchSharp TF32+BF16 | 566.46 | **비김 (1.00×)** |
| **T5 학습** | 6층 Mini-GPT (풀파워) | PyTorch `compile`+SDPA+BF16 | 455.16 | TorchSharp SDPA+TF32+BF16 | 936.74 | **Python 2.06×** |

89건 전체에서 Python·C# 간 체크섬 불일치 경고는 **0건**입니다(`results/summary.json`).

---

## 트랙별로 뜯어보기

### Track 1 (CPU 6종목): 문자열·앱 로직은 C#, 수치 행렬·루프는 BLAS와 Numba가 따라붙는다

편법을 없애려고 Track 1의 6개 종목 모두 **평범하게 짠 표준 C#**과 **Span·SIMD 튜닝 C#**을 나란히 쟀고, 컨테이너의 cgroup v2 할당량(**14스레드**)에 양쪽 스레드 수를 똑같이 맞췄습니다.

- **1A — NDJSON 파싱·집계 (25만 줄, 34.7 MB):** C# JIT `Utf8JsonReader`가 **95.97 ms**(초당 260만 줄), 평범한 `System.Text.Json` 소스 생성기도 **145.68 ms**를 찍었습니다. Rust 기반 Python `orjson`은 **269.84 ms**(2.81배 느림)였는데, 파싱 자체는 빨라도 줄마다 Python `dict`를 만들고 집계 루프를 인터프리터에서 돌려야 하기 때문입니다. 기본 `json`은 **804.57 ms**였습니다.
- **1B — 정규식 로그 추출 (25만 줄):** 평범하게 짠 `[GeneratedRegex]`(`rx.Matches`)는 매칭 83,588건마다 `Match`·`Group` 객체를 힙에 찍어 내느라 JIT **119.52 ms**, NativeAOT **100.47 ms**로 오히려 Python `re`(**94.88 ms**)보다 느렸습니다. 힙 할당이 없는 `EnumerateMatches(ReadOnlySpan<char>)`로 바꾸자 JIT **17.02 ms**, NativeAOT **19.71 ms**로 뚝 떨어지며 Python보다 **5.57배** 빨라졌습니다.
- **1C — RAG 코사인 Top-10 (20만×768, 32쿼리)과 컨테이너 스레드 함정:**
  - 처음 환경변수를 안 묶고 돌렸을 때 OpenBLAS는 컨테이너 cgroup v2 한도(`1360000 100000` = 14 vCPU)를 무시하고 호스트 128코어 기준으로 스레드를 띄워 **109.41 ms**까지 밀렸습니다. 반면 .NET은 cgroup 한도를 기본으로 읽어 14스레드로 깔끔하게 돌았습니다.
  - `OPENBLAS_NUM_THREADS=14`, `OMP_NUM_THREADS=14`로 스레드 수를 똑같이 맞추자 **Python NumPy BLAS GEMM이 109.41 ms → 32.71 ms(초당 1.96억 내적)로 3.3배 빨라지며** 89줄짜리 C# CacheBlocked SIMD(**38.06 ms**)를 단 11줄로 **1.16배** 앞섰습니다.
  - 쿼리마다 586 MB 코퍼스를 새로 훑던 일반 C# `TensorPrimitives.Dot`은 **213.55 ms**(NativeAOT) / **315.93 ms**(JIT)였는데, 256개 단위로 L2 캐시 블로킹을 넣자 8.3배 빨라졌습니다. Numba `@njit(parallel=True)`는 **351.29 ms**(LLVM 첫 컴파일 **1.75초** 별도)로 가장 뒤처졌습니다.
- **1D — 커스텀 토크나이저·어휘 빈도 집계 (475만 토큰, 고유 어휘 681,747개):** 딱 맞는 C 라이브러리 함수가 없는 문자열 구간에서는 튜닝을 안 해도 C#이 빠릅니다. 평범한 C# `string.Split` + `Dictionary`가 **526.68 ms**(JIT) / **554.15 ms**(NativeAOT)로 Python `str.translate` + `split` + `Counter`(**780.50 ms**)와 `re.findall` + `Counter`(**1,087.78 ms**)를 둘 다 앞섰습니다. 여기에 SIMD `SearchValues<char>`와 `Dictionary.GetAlternateLookup<ReadOnlySpan<char>>`를 쓰자 **247.16 ms**(JIT) / **286.90 ms**(NativeAOT)로 Python 최고 기록보다 **3.16배** 빨라졌습니다.
- **1E — CSR 다익스트라 최단경로 (15만 노드, 90만 간선):** 순수 Python `heapq`는 **551.36 ms**가 걸렸습니다. NumPy 플랫 배열로 이진 힙을 직접 짜서 Numba `@njit`에 넣으면 **48.44 ms**까지 따라붙습니다(11.4배 가속, 대신 LLVM 컴파일 **534.5 ms**와 72줄의 수동 힙 구현이 필요). C#은 JIT `Custom StructHeap`이 **41.58 ms**(콜드 49.2 ms), 평범한 표준 라이브러리 `PriorityQueue<int, double>`도 **43.97 ms**(JIT) / **44.80 ms**(NativeAOT, 콜드 47.2 ms)로 수동 힙과 6%밖에 차이 안 났습니다.
- **1F — 멀티코어·비동기 생산자-소비자 파이프라인 (4,096 × 8 KB FNV-1a 청크, 14스레드):** Python 동시성의 명암이 한눈에 갈렸습니다.
  - **Python 기본 동시성 도구끼리 붙으면 C#이 두 자릿수~세 자릿수 차이로 앞섭니다.** C# NativeAOT `Parallel.For`는 **1.41 ms**(콜드 **1.8 ms**), 백프레셔가 있는 `Channel<int>` + `async/await`도 **3.76 ms**(콜드 **4.9 ms**)에 끝났습니다. 반면 Python은 풀을 미리 띄워 둔 `multiprocessing`이 **170.54 ms**(C# `Channel`보다 45배, `Parallel.For`보다 121배 느림), `asyncio.Queue`가 **1,478.87 ms**(393배 느림), 14스레드 `threading`은 GIL 경합 때문에 **2,608.27 ms**로 단일 스레드 `asyncio`보다 느렸습니다. 청크마다 `@njit(nogil=True)`를 `ThreadPoolExecutor`로 넘겨도 Python↔네이티브 Future 경계를 4,096번 오가는 비용 때문에 **179.30 ms**에 묶였습니다.
  - **루프 전체를 Numba `@njit(parallel=True)` + `prange`로 밀어 넣으면 1.31 ms까지 내려옵니다.** C# NativeAOT(1.41 ms)를 근소하게 앞서지만, 데이터가 평면 숫자 배열로 정리돼 있어야 하고 첫 LLVM 컴파일에 **643.3 ms**가 듭니다(NativeAOT는 1.8 ms).

.NET 11에서 눈에 띈 공통 패턴: **Dynamic PGO가 켜진 CoreCLR JIT가 CPU 6종목 중 5개에서 NativeAOT보다 정상 상태 속도가 9~23% 빨랐습니다.** 대신 **NativeAOT는 메모리를 덜 쓰고(117~1,455 MB vs 150~1,534 MB), 콜드 스타트가 압도적이며, `1F` 멀티코어 `Parallel.For`·`Channel+async`에서는 JIT보다 2~4배 빨랐습니다.**

### Track 2 (커스텀 GPU 커널): 순수 C# PTX가 Triton·CUDA C와 나란히 선다

RTX 4090의 L2 캐시(72 MB) 때문에 대역폭이 부풀려지지 않도록 매 반복 직전에 256 MB 더미 GPU 버퍼를 덮어써 L2를 비우고 쟀습니다.

- **Black-Scholes 1,000만 건 (`2A`):** 순수 C#을 ILGPU(`O2` + `MathMode.Fast`)로 PTX까지 컴파일하니 **0.30 ms**(초당 333.6억 건)로 CuPy CUDA C(**0.30 ms**), Triton(**0.33 ms**), `torch.compile`(**0.35 ms**)과 동급이었습니다. Numba CUDA는 **1.69 ms**, 연산마다 커널을 따로 띄우는 PyTorch Eager는 **5.34 ms**였습니다.
- **4K 5×5 가우시안 Conv2D (`2B`):** 단순 글로벌 메모리 ILGPU는 **4.42 ms**였지만, 16×16 스레드 블록이 20×20 할로 타일을 `SharedMemory`에 올리도록 고치자 **0.33 ms**로 **13.4배** 빨라지며 PyTorch cuDNN(**0.36 ms**)을 근소하게 앞섰습니다. 1·2위는 CuPy CUDA C(**0.18 ms**)와 Triton(**0.21 ms**)이었습니다.
- **GPU RAG 코사인 (`2C`):** PyTorch(**0.79 ms**)와 TorchSharp(**0.77 ms**) 둘 다 NVIDIA cuBLAS GEMM을 호출해 비겼습니다. 직접 짠 Triton(**20.76 ms**)과 ILGPU(**72.30 ms**)는 cuBLAS 근처에도 못 갔습니다.

### Track 3 (초소형 커널 대량 발사): CUDA Graph가 1등, 개별 발사는 ILGPU가 앞선다

GPU 메모리에 올려 둔 작은 벡터(`N=1024`)에 `y = 0.9999 * x + 0.0001`을 10,000번 쐈습니다.

- **PyTorch CUDA Graph (`16.73 ms`):** 1만 번의 연산을 그래프로 녹화해 GPU 안에서 재생하므로 호스트 언어 오버헤드가 사라집니다.
- **C# ILGPU (`25.84 ms`):** 그래프 없이 호스트에서 1만 번 직접 쏠 때는 C#이 CuPy(**45.43 ms**), PyTorch Eager(**101.61 ms**), Numba CUDA(**301.54 ms**)를 모두 앞섰습니다.
- **TorchSharp Eager (`99.27 ms`) vs PyTorch Eager (`101.61 ms`):** 둘 다 LibTorch C++ 디스패처를 타기 때문에 거의 같습니다.

### Track 4 (GPU 추론 서빙): 순수 GPU는 `IoBinding`으로 비기고, 실서비스 E2E에서 C#이 3.2배 벌린다

두 언어 모두 같은 `vision_net.onnx`(ResNet풍 CNN)와 `embed_net.onnx`(6층 Transformer)를 불러왔습니다.

- **순수 GPU에서는 언어보다 `IoBinding` 유무가 훨씬 크다:** CUDA 메모리에 입출력을 고정하니 Batch=64에서 Python ORT는 **119.33 ms → 60.28 ms**, C# ORT는 **91.15 ms → 60.33 ms**로 뚝 떨어졌습니다. Batch=1(`4A`)에서는 C# ORT `IoBinding`(**35.99 ms**)이 Python ORT `IoBinding`(**41.88 ms**)보다 1.16배, PyTorch `torch.compile`(**101.05 ms**)보다 **2.81배** 빨랐습니다. Batch=64(`4A`)는 `torch.compile`(**52.86 ms**, 첫 컴파일 3.66초)이 1등이었고, Transformer(`4B`)는 C#(**49.48 ms**)과 Python(**49.86 ms**)이 비겼습니다.
- **E2E 서빙(`4C`)에서 격차가 크게 벌어진다:** 원본 `uint8` 224×224 이미지 256장을 `CPU 전처리(HWC→NCHW·정규화) → GPU ORT 추론 → CPU Softmax·Top-5`까지 한 번에 돌린 결과:
  - **1스레드:** C# **129.26 ms**(1,980 req/s) vs Python **311.74 ms**(821 req/s) → **C# 2.41배 빠름**
  - **8스레드:** C# **40.13 ms**(6,379 req/s) vs Python **128.84 ms**(1,987 req/s) → **C# 3.21배 빠름**, 호스트 RAM도 783 MB 덜 썼습니다(1,144 MB vs 1,927 MB).

### Track 5 (GPU 딥러닝 학습): 엄격 FP32는 동급, 트랜스포머 풀파워는 Python이 2배 앞선다

- **5A 엄격 FP32 (양쪽 모두 `allow_tf32 = false`):**
  - ConvNet + CPU 이미지 증강 DataLoader: C# TorchSharp **744.48 ms** vs Python PyTorch **748.22 ms** (**비김**).
  - 6층 Mini-GPT(`vocab=4096, d=384, L=6, H=6, seq=256`): Python **1238.69 ms** vs C# **1251.23 ms** (**비김**).
- **5B 풀파워 (양쪽 모두 `allow_tf32 = true` + `scaled_dot_product_attention`):**
  - ConvNet + DataLoader: C# TF32+BF16 **566.46 ms**(콜드 스타트 0.88초) vs Python `torch.compile`+BF16 **566.90 ms**(콜드 스타트 8.26초). CPU 증강과 cuDNN 컨볼루션이 이미 병목이라 비겼습니다.
  - 6층 Mini-GPT: **Python `torch.compile` + SDPA + BF16 AMP + fused AdamW가 455.16 ms(초당 71.99만 토큰)**를 찍었습니다. 컴파일러와 AMP가 없는 C# TorchSharp(SDPA + TF32 + 순수 BF16)는 **936.74 ms(초당 34.98만 토큰)**로 **2.06배 느렸습니다**.

---

## 코드 줄 수(LoC)와 피크 메모리·VRAM 비교

속도 숫자만 보면 그 속도를 내려고 코드를 얼마나 더 짜야 하는지가 가려집니다. 아래는 실제 벤치마크 소스에서 빈 줄과 주석을 제외하고 직접 센 줄 수입니다.

### Track 1 함수 단위 LoC — 평범한 C# vs 튜닝 C# vs Python

| 종목 | Python 최고 (줄 수) | 평범한 표준 C# (줄 수 / ms) | Span·SIMD 튜닝 C# (줄 수 / ms) |
|---|---:|---:|---:|
| **1A NDJSON** | `orjson`: **21줄** (269.84 ms) | STJ SourceGen: **33줄** (145.68 ms) | `Utf8JsonReader`: **51줄** (95.97 ms) |
| **1B 정규식** | stdlib `re`: **9줄** (94.88 ms) | `GeneratedRegex`: **14줄** (100.47 ms) | `EnumerateMatches`: **21줄** (17.02 ms) |
| **1C RAG Top-10** | NumPy BLAS: **11줄** (32.71 ms) | `TensorPrimitives`: **41줄** (213.55 ms) | CacheBlocked SIMD: **89줄** (38.06 ms) |
| **1D 토크나이저** | `translate+split`: **5줄** (780.50 ms) | `Split+Dictionary`: **14줄** (526.68 ms) | `SearchValues+Span`: **23줄** (247.16 ms) |
| **1E 다익스트라** | `heapq`: **30줄** (551.36 ms) / Numba: **72줄** (48.44 ms) | `PriorityQueue`: **36줄** (43.97 ms) | Custom `StructHeap`: **97줄** (41.58 ms) |
| **1F 동시성** | `multiproc`: **15줄** (170.54 ms) / Numba `prange`: **19줄** (1.31 ms) | `Parallel.For`: **22줄** (1.41 ms) | `Channel+async`: **44줄** (3.76 ms) |

### 5개 트랙 전체 파일 LoC

| 트랙 | Python 파일 LoC | C# 파일 LoC | C# / Py 비율 | 비고 |
|---|---:|---:|---:|---|
| Track 1 (`1A`–`1F` CPU) | 522 | 728 | 1.39× | C#은 6종목 모두 표준 구현 + 튜닝 구현 2벌 포함 |
| Track 2 (`2A`–`2C` GPU 커널) | 445 | 371 | 0.83× | Python은 4개 백엔드(PyTorch·Triton·Numba·CuPy), C#은 2개 |
| Track 3 (`3A` GPU 디스패치) | 156 | 96 | 0.62× | Python 4개 백엔드 vs C# 2개 |
| Track 4 (`4A`–`4C` GPU 추론) | 335 | 300 | 0.90× | 동일한 ORT `IoBinding` + E2E 서빙 |
| Track 5 (`5A`–`5B` GPU 학습) | 312 | 375 | 1.20× | C# 쪽 `NewDisposeScope` 및 모듈 선언 보일러플레이트 추가 |
| 공용 하네스 | 174 | 191 | 1.10× | 타이머, RAM·VRAM 측정, 바이너리 로더 |

### Track 5 학습: 속도·콜드 스타트·호스트 RAM·VRAM

| 종목 | 언어 | 구현 | 중앙값 (ms) | 콜드 스타트 (ms) | 피크 RAM (MB) | 측정 VRAM (MB)* |
|---|---|---|---:|---:|---:|---:|
| **5A ConvNet FP32** | Python | PyTorch Eager (4W) | 748.22 | 1,150.1 | 1,447 | 753 *(alloc)* |
| **5A ConvNet FP32** | C# | TorchSharp Eager (Par) | 744.48 | 1,258.9 | 1,223 | 1,620 *(smi)* |
| **5A Mini-GPT FP32** | Python | PyTorch Eager | 1,238.69 | 1,394.9 | 1,530 | 2,171 *(alloc)* |
| **5A Mini-GPT FP32** | C# | TorchSharp Eager | 1,251.23 | 1,304.3 | 1,306 | 3,076 *(smi)* |
| **5B ConvNet 풀파워** | Python | PyTorch `compile`+BF16 | 566.90 | 8,261.8 | 1,934 | 659 *(alloc)* |
| **5B ConvNet 풀파워** | C# | TorchSharp TF32+BF16 | 566.46 | 881.3 | 1,593 | 3,086 *(smi)* |
| **5B Mini-GPT 풀파워** | Python | PyTorch `compile`+SDPA+BF16 | **455.16** | 8,921.0 | 1,987 | **1,505** *(alloc)* |
| **5B Mini-GPT 풀파워** | C# | TorchSharp SDPA+TF32+BF16 | 936.74 | 890.8 | 1,593 | 3,104 *(smi)* |

*\*VRAM 측정 방식 참고:* Python은 매 종목마다 초기화한 `torch.cuda.max_memory_allocated()`(실제 활성 텐서 피크)를 기록해, `torch.compile` + BF16 AMP가 Mini-GPT 활성 메모리를 **2,171 MB → 1,505 MB로 30.7% 줄여 준 것**이 그대로 잡힙니다. 반면 TorchSharp `0.107.0`에는 `max_memory_allocated()` API가 없어 프로세스 전체의 `nvidia-smi` 예약 VRAM(CUDA 컨텍스트 + 같은 프로세스 내 이전 실행에서 남은 LibTorch 캐싱 풀 포함)을 기록했습니다. 두 열의 절대 MB를 1:1로 직접 비교하면 안 되며, 핵심 차이는 Python 쪽 그래프 퓨전·AMP가 만들어 내는 31% 활성 메모리 절감입니다.

---

## C#으로 GPU 코드를 짜면서 실제로 밟은 함정

TorchSharp `0.107.0`으로 Track 3~5를 짜면서 Python에서는 겪지 않을 걸림돌 세 가지를 만났습니다.

1. **VRAM 수동 해제 (`NewDisposeScope`):** .NET GC는 작은 C# 래퍼 객체만 볼 뿐 GPU VRAM 몇 GB를 점유했는지 모릅니다. 학습 스텝마다 `using var _ = torch.NewDisposeScope()`를 빠뜨리면 금방 VRAM OOM이 납니다.
2. **인플레이스 연산 핸들 함정:** `using var t = buf.mul_(alpha)`처럼 쓰면 첫 반복에서 `buf` 자체가 해제돼 다음 줄에서 `Tensor invalid -- empty handle`로 죽습니다. 반대로 긴 루프에 `DisposeScope` 하나만 두면 핸들이 쌓여서 중간마다 `MoveToOuterDisposeScope()`와 `DisposeEverythingBut(buf)`를 직접 불러 정리해야 합니다.
3. **컴파일러·AMP 공백:** `TorchSharp.dll 0.107.0` 어셈블리를 직접 열어 보니 `torch.compile`, `torch.amp.autocast`, `GradScaler`가 아직 없었습니다. 심지어 `scaled_dot_product_attention`의 causal 인자 이름은 `0.107.0`에서 `is_casual`로 오타가 나 있어 위치 인자로 `true`를 넘겼습니다.

---

## 정리

파이토치를 C#으로 갈아엎을 이유는 없고, 반대로 GPU 바깥 코드까지 전부 Python으로 버틸 이유도 없습니다.

- **모델 학습, 커스텀 CUDA 커널, BLAS 중심 선형대수는 Python이 낫습니다.** `torch.compile`, BF16 AMP, fused AdamW, CUDA Graph, Triton·CuPy, 그리고 `OPENBLAS_NUM_THREADS`만 제대로 묶은 NumPy까지 합치면 더 짧은 코드로 1.5~2배 속도를 뽑습니다.
- **모델 바깥의 서빙과 데이터 파이프라인에서는 현대 C#(.NET 11)이 분명한 카드입니다.** CPU 전·후처리가 섞인 멀티스레드 ONNX GPU 서빙(8스레드 3.21배, RAM 783 MB 절약), 문자열·JSON·토크나이저·그래프 CPU 파이프라인(`orjson`·`re`·`Counter` 대비 2.8~5.6배), GIL이나 pickle IPC 없는 네이티브 공유 메모리 동시성(`Parallel.For`·`Channel<T>` 1.4~3.8 ms), 그리고 2 ms 콜드 스타트의 단일 NativeAOT 바이너리가 필요할 때 강점이 뚜렷합니다.

---

## 측정 환경과 비용

- **장비:** RunPod Secure Cloud (`US-NC-1`), `NVIDIA GeForce RTX 4090` (24 GB VRAM), 드라이버 `595.112.07`, CUDA `12.8.93`, `AMD EPYC 75F3` (cgroup v2 **14스레드** 할당 / 62 GB RAM), Ubuntu 24.04. Track 2~5는 1차 Pod(`$0.90/hr`, 약 13분 ≈ `$0.19`), 확장된 Track 1 전체 6종목은 동일한 `US-NC-1` `AMD EPYC 75F3` 14스레드 2차 Pod(`$0.89/hr`, 약 9분 ≈ `$0.13`)에서 측정했습니다. **총 RunPod 실비용 약 $0.32(약 450원).**
- **Python:** Python `3.12.3`, PyTorch `2.8.0+cu128`, Triton `3.4.0`, CuPy `14.2.0`, NumPy `2.5.4`, Numba `0.68.1`, `orjson 3.13.0`, `onnxruntime-gpu 1.26.0` (`OPENBLAS_NUM_THREADS=14`, `OMP_NUM_THREADS=14`, `NUMBA_NUM_THREADS=14`).
- **C#:** .NET SDK `11.0.100` (런타임 `11.0.0`, JIT + NativeAOT `IlcInstructionSet=native`), `System.Numerics.Tensors 10.0.15`, `ILGPU 1.5.3`, `Microsoft.ML.OnnxRuntime.Gpu.Linux 1.26.0`, `TorchSharp-cuda-linux 0.107.0` (LibTorch `2.10.0` CUDA 12.8).

---

## 직접 돌려 보기

```bash
bash setup.sh       # .NET 11 SDK, clang, Python GPU 패키지 설치 및 JIT/NativeAOT/TrackGpu 빌드
bash run_all.sh     # cgroup 스레드 자동 설정, 데이터·ONNX 생성, 89건 전체 실행 및 리포트 생성
```

- 원본 JSON 결과 및 리포트: [`results/`](results/) ([`results/report.md`](results/report.md), [`results/summary.json`](results/summary.json))
- 영/한 전환 웹 아티클: [`index.html`](index.html)
- 사전 방법론 감사 문서: [`docs/benchmark_research_audit.html`](docs/benchmark_research_audit.html)
