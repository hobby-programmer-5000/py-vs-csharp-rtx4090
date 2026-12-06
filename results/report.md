# Python vs Modern C# (RunPod GPU + CPU) Benchmark Report

- **GPU:** `NVIDIA GeForce RTX 4090`
- **CPU Threads:** `14`
- **Python:** `3.12.3`
- **.NET Runtime:** `11.0.0`

## Track1_CPU

### `1A_ndjson_parse_agg`

| Rank | Lang | Implementation | Median (ms) | Rel. | P95 (ms) | Cold Start (ms) | Throughput | Peak RAM (MB) | Peak VRAM (MB) | Checksum |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **C#** | C# (JIT) Utf8JsonReader | **95.97** | 1.00× (fastest) | 98.00 | 109.6 | 2,604,891.1 lines/s | 150 | - | `cnt=97156,bytes=3188677883,lat=14433094.34` |
| 2 | **C#** | C# (NativeAOT) Utf8JsonReader | **118.39** | 1.23× | 134.74 | 117.4 | 2,111,636.3 lines/s | 117 | - | `cnt=97156,bytes=3188677883,lat=14433094.34` |
| 3 | **C#** | C# (JIT) STJ SourceGen | **145.68** | 1.52× | 151.28 | 465.7 | 1,716,151.3 lines/s | 150 | - | `cnt=97156,bytes=3188677883,lat=14433094.34` |
| 4 | **C#** | C# (NativeAOT) STJ SourceGen | **216.72** | 2.26× | 231.50 | 224.4 | 1,153,572.3 lines/s | 117 | - | `cnt=97156,bytes=3188677883,lat=14433094.34` |
| 5 | **Python** | Python orjson (Rust) | **269.84** | 2.81× | 271.62 | 269.4 | 926,471.1 lines/s | 215 | - | `cnt=97156,bytes=3188677883,lat=14433094.34` |
| 6 | **Python** | Python stdlib json | **804.57** | 8.38× | 808.54 | 786.2 | 310,724.0 lines/s | 215 | - | `cnt=97156,bytes=3188677883,lat=14433094.34` |

### `1B_regex_log_extract`

| Rank | Lang | Implementation | Median (ms) | Rel. | P95 (ms) | Cold Start (ms) | Throughput | Peak RAM (MB) | Peak VRAM (MB) | Checksum |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **C#** | C# (JIT) GenRegex ZeroAlloc | **17.02** | 1.00× (fastest) | 17.08 | 26.7 | 14,684,977.9 lines/s | 549 | - | `cnt=83588,bytes=2744381571,xor=361003` |
| 2 | **C#** | C# (NativeAOT) GenRegex ZeroAlloc | **19.71** | 1.16× | 19.85 | 47.0 | 12,686,105.2 lines/s | 419 | - | `cnt=83588,bytes=2744381571,xor=361003` |
| 3 | **Python** | Python stdlib re | **94.88** | 5.57× | 100.46 | 107.3 | 2,634,963.0 lines/s | 215 | - | `cnt=83588,bytes=2744381571,xor=361003` |
| 4 | **C#** | C# (NativeAOT) GeneratedRegex | **100.47** | 5.90× | 148.41 | 128.2 | 2,488,191.0 lines/s | 419 | - | `cnt=83588,bytes=2744381571,xor=361003` |
| 5 | **C#** | C# (JIT) GeneratedRegex | **119.52** | 7.02× | 149.64 | 317.5 | 2,091,638.9 lines/s | 549 | - | `cnt=83588,bytes=2744381571,xor=361003` |

### `1C_rag_cosine_topk10`

| Rank | Lang | Implementation | Median (ms) | Rel. | P95 (ms) | Cold Start (ms) | Throughput | Peak RAM (MB) | Peak VRAM (MB) | Checksum |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **Python** | Python NumPy (BLAS GEMM) | **32.71** | 1.00× (fastest) | 38.81 | 36.0 | 195,678,244.9 dots/s | 1370 | - | `idx=31852355,score=47.1320` |
| 2 | **C#** | C# (JIT) CacheBlocked SIMD | **38.06** | 1.16× | 41.37 | 57.4 | 168,135,222.8 dots/s | 1120 | - | `idx=31852355,score=47.1320` |
| 3 | **C#** | C# (NativeAOT) CacheBlocked SIMD | **42.41** | 1.30× | 45.61 | 52.8 | 150,922,751.1 dots/s | 974 | - | `idx=31852355,score=47.1320` |
| 4 | **C#** | C# (NativeAOT) TensorPrimitives | **213.55** | 6.53× | 240.05 | 171.8 | 29,969,548.1 dots/s | 974 | - | `idx=31852355,score=47.1320` |
| 5 | **C#** | C# (JIT) TensorPrimitives | **315.93** | 9.66× | 319.16 | 555.3 | 20,257,966.2 dots/s | 1118 | - | `idx=31852355,score=47.1320` |
| 6 | **Python** | Python Numba (@njit parallel) | **351.29** | 10.74× | 385.49 | 1750.0 | 18,218,815.9 dots/s | 1418 | - | `idx=31852355,score=47.1320` |

### `1D_custom_tokenizer_vocab`

| Rank | Lang | Implementation | Median (ms) | Rel. | P95 (ms) | Cold Start (ms) | Throughput | Peak RAM (MB) | Peak VRAM (MB) | Checksum |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **C#** | C# (JIT) SearchValues+Span | **247.16** | 1.00× (fastest) | 275.07 | 278.0 | 140.3 MB/s | 1534 | - | `toks=4750000,vocab=681747,top=250000` |
| 2 | **C#** | C# (NativeAOT) SearchValues+Span | **286.90** | 1.16× | 293.16 | 321.9 | 120.9 MB/s | 1418 | - | `toks=4750000,vocab=681747,top=250000` |
| 3 | **C#** | C# (JIT) Split+Dictionary | **526.68** | 2.13× | 583.48 | 690.6 | 65.8 MB/s | 1534 | - | `toks=4750000,vocab=681747,top=250000` |
| 4 | **C#** | C# (NativeAOT) Split+Dictionary | **554.15** | 2.24× | 576.90 | 666.7 | 62.6 MB/s | 1407 | - | `toks=4750000,vocab=681747,top=250000` |
| 5 | **Python** | Python translate+split+Counter | **780.50** | 3.16× | 794.67 | 779.0 | 44.4 MB/s | 1740 | - | `toks=4750000,vocab=681747,top=250000` |
| 6 | **Python** | Python re.findall + Counter | **1087.78** | 4.40× | 1093.51 | 1099.2 | 31.9 MB/s | 1705 | - | `toks=4750000,vocab=681747,top=250000` |

### `1E_dijkstra_graph_csr`

| Rank | Lang | Implementation | Median (ms) | Rel. | P95 (ms) | Cold Start (ms) | Throughput | Peak RAM (MB) | Peak VRAM (MB) | Checksum |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **C#** | C# (JIT) Custom StructHeap | **41.58** | 1.00× (fastest) | 42.09 | 49.2 | 21,645,386.1 edges/s | 1534 | - | `reach=150000,sum=7578280.84` |
| 2 | **C#** | C# (JIT) PriorityQueue | **43.97** | 1.06× | 45.26 | 200.2 | 20,469,432.3 edges/s | 1534 | - | `reach=150000,sum=7578280.84` |
| 3 | **C#** | C# (NativeAOT) PriorityQueue | **44.80** | 1.08× | 45.08 | 47.2 | 20,091,034.7 edges/s | 1418 | - | `reach=150000,sum=7578280.84` |
| 4 | **C#** | C# (NativeAOT) Custom StructHeap | **48.30** | 1.16× | 48.54 | 48.2 | 18,631,727.4 edges/s | 1423 | - | `reach=150000,sum=7578280.84` |
| 5 | **Python** | Python Numba (@njit heap) | **48.44** | 1.17× | 48.57 | 534.5 | 18,579,865.2 edges/s | 1740 | - | `reach=150000,sum=7578280.84` |
| 6 | **Python** | Python stdlib heapq | **551.36** | 13.26× | 574.66 | 529.5 | 1,632,334.6 edges/s | 1740 | - | `reach=150000,sum=7578280.84` |

### `1F_concurrency_pipeline`

| Rank | Lang | Implementation | Median (ms) | Rel. | P95 (ms) | Cold Start (ms) | Throughput | Peak RAM (MB) | Peak VRAM (MB) | Checksum |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **Python** | Python Numba (@njit prange) | **1.31** | 1.00× (fastest) | 1.32 | 643.3 | 3,118,756.1 chunks/s | 1740 | - | `cnt=4096,xor=28e63dd2b18bb31d` |
| 2 | **C#** | C# (NativeAOT) Parallel.For (14T) | **1.41** | 1.07× | 1.42 | 1.8 | 2,915,095.0 chunks/s | 1455 | - | `cnt=4096,xor=28e63dd2b18bb31d` |
| 3 | **C#** | C# (JIT) Parallel.For (14T) | **2.81** | 2.14× | 3.01 | 11.0 | 1,456,769.9 chunks/s | 1534 | - | `cnt=4096,xor=28e63dd2b18bb31d` |
| 4 | **C#** | C# (NativeAOT) Channel+async (14W) | **3.76** | 2.86× | 4.31 | 4.9 | 1,089,680.5 chunks/s | 1455 | - | `cnt=4096,xor=28e63dd2b18bb31d` |
| 5 | **C#** | C# (JIT) Channel+async (14W) | **15.14** | 11.53× | 19.32 | 22.7 | 270,538.0 chunks/s | 1534 | - | `cnt=4096,xor=28e63dd2b18bb31d` |
| 6 | **Python** | Python multiprocessing (14P) | **170.54** | 129.88× | 173.06 | 256.3 | 24,017.9 chunks/s | 1740 | - | `cnt=4096,xor=28e63dd2b18bb31d` |
| 7 | **Python** | Python Numba nogil+Pool (14T) | **179.30** | 136.56× | 199.83 | 298.1 | 22,844.1 chunks/s | 1740 | - | `cnt=4096,xor=28e63dd2b18bb31d` |
| 8 | **Python** | Python asyncio.Queue (14W) | **1478.87** | 1126.33× | 1501.85 | 1505.2 | 2,769.7 chunks/s | 1740 | - | `cnt=4096,xor=28e63dd2b18bb31d` |
| 9 | **Python** | Python threading (14T, GIL) | **2608.27** | 1986.50× | 3002.21 | 2387.0 | 1,570.4 chunks/s | 1740 | - | `cnt=4096,xor=28e63dd2b18bb31d` |

## Track2_GPU_Kernel

### `2A_black_scholes_10M`

| Rank | Lang | Implementation | Median (ms) | Rel. | P95 (ms) | Cold Start (ms) | Throughput | Peak RAM (MB) | Peak VRAM (MB) | Checksum |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **C#** | C# ILGPU (O2+FastMath PTX) | **0.30** | 1.00× (fastest) | 0.30 | 0.5 | 33,355,570,380.2 opts/s | 479 | 882 | `mean=26.67290` |
| 2 | **Python** | Python CuPy RawKernel (CUDA C) | **0.30** | 1.02× | 0.31 | 0.3 | 32,758,752,610.4 opts/s | 1599 | - | `mean=26.67290` |
| 3 | **Python** | Python Triton Custom Kernel | **0.33** | 1.09× | 0.33 | 0.3 | 30,709,512,019.4 opts/s | 1346 | 485 | `mean=26.67290` |
| 4 | **Python** | Python PyTorch torch.compile | **0.35** | 1.16× | 0.35 | 0.3 | 28,722,426,581.5 opts/s | 1338 | 523 | `mean=26.67290` |
| 5 | **Python** | Python Numba CUDA Kernel | **1.69** | 5.62× | 1.70 | 1.7 | 5,930,765,546.8 opts/s | 1438 | - | `mean=26.67290` |
| 6 | **Python** | Python PyTorch Eager CUDA | **5.34** | 17.80× | 5.35 | 5.3 | 1,872,255,206.8 opts/s | 1197 | 952 | `mean=26.67290` |

### `2B_conv2d_5x5_4k`

| Rank | Lang | Implementation | Median (ms) | Rel. | P95 (ms) | Cold Start (ms) | Throughput | Peak RAM (MB) | Peak VRAM (MB) | Checksum |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **Python** | Python CuPy RawKernel (CUDA C) | **0.18** | 1.00× (fastest) | 0.18 | 0.2 | 92,484,330,577.5 pix/s | 1832 | - | `mean=0.50000` |
| 2 | **Python** | Python Triton Custom Kernel | **0.21** | 1.17× | 0.21 | 0.2 | 78,995,242,812.3 pix/s | 1754 | 677 | `mean=0.50000` |
| 3 | **C#** | C# ILGPU SharedMem Tiled | **0.33** | 1.82× | 0.33 | 0.6 | 50,848,660,795.6 pix/s | 683 | 770 | `mean=0.50000` |
| 4 | **Python** | Python PyTorch F.conv2d (cuDNN) | **0.36** | 2.00× | 0.37 | 0.9 | 46,192,135,985.6 pix/s | 1744 | 741 | `mean=0.50000` |
| 5 | **Python** | Python Numba CUDA Kernel | **1.56** | 8.65× | 1.57 | 1.7 | 10,701,991,883.1 pix/s | 1832 | - | `mean=0.50000` |
| 6 | **C#** | C# ILGPU Naive (O2+FastMath) | **4.42** | 24.41× | 4.46 | 6.1 | 3,788,854,595.7 pix/s | 616 | 770 | `mean=0.50000` |

### `2C_gpu_rag_cosine_200kx768`

| Rank | Lang | Implementation | Median (ms) | Rel. | P95 (ms) | Cold Start (ms) | Throughput | Peak RAM (MB) | Peak VRAM (MB) | Checksum |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **C#** | C# TorchSharp cuBLAS GEMM | **0.77** | 1.00× (fastest) | 0.78 | 1.2 | 8,306,294,613.9 dots/s | 2258 | 1760 | `top1_idx=3313058,top1_sum=5.1648` |
| 2 | **Python** | Python PyTorch cuBLAS GEMM | **0.79** | 1.02× | 0.79 | 0.9 | 8,116,883,283.6 dots/s | 2938 | 1320 | `top1_idx=3313058,top1_sum=5.1648` |
| 3 | **Python** | Python Triton Custom Kernel | **20.76** | 26.96× | 20.77 | 20.7 | 308,291,816.7 dots/s | 2938 | 1320 | `top1_idx=3313058,top1_sum=5.1648` |
| 4 | **C#** | C# ILGPU SharedMem QueryTile | **72.30** | 93.89× | 72.64 | 72.4 | 88,523,851.0 dots/s | 1262 | 1256 | `top1_idx=3313058,top1_sum=5.1648` |
| 5 | **C#** | C# ILGPU Naive (O2+FastMath) | **73.66** | 95.67× | 73.88 | 73.7 | 86,881,091.0 dots/s | 1262 | 1256 | `top1_idx=3313058,top1_sum=5.1648` |

## Track3_GPU_Dispatch

### `3A_tiny_launch_10k_steps`

| Rank | Lang | Implementation | Median (ms) | Rel. | P95 (ms) | Cold Start (ms) | Throughput | Peak RAM (MB) | Peak VRAM (MB) | Checksum |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **Python** | Python PyTorch CUDA Graph | **16.73** | 1.00× (fastest) | 16.75 | 18.9 | 597,582.9 steps/s | 977 | - | `mean=0.99999` |
| 2 | **C#** | C# ILGPU CUDA (10k launches) | **25.84** | 1.54× | 26.75 | 33.9 | 387,043.3 steps/s | 226 | 388 | `mean=0.99990` |
| 3 | **Python** | Python CuPy RawKernel (10k) | **45.43** | 2.71× | 45.61 | 213.0 | 220,116.1 steps/s | 1059 | - | `mean=0.99990` |
| 4 | **C#** | C# TorchSharp Eager (20k ops) | **99.27** | 5.93× | 101.36 | 151.3 | 100,740.5 steps/s | 617 | 450 | `mean=0.99999` |
| 5 | **Python** | Python PyTorch Eager (20k ops) | **101.61** | 6.07× | 101.77 | 134.5 | 98,410.4 steps/s | 816 | - | `mean=0.99999` |
| 6 | **Python** | Python Numba CUDA (10k) | **301.54** | 18.02× | 307.78 | 447.0 | 33,163.4 steps/s | 1125 | - | `mean=0.99990` |

## Track4_GPU_Inference

### `4A_vision_pure_b1_x100`

| Rank | Lang | Implementation | Median (ms) | Rel. | P95 (ms) | Cold Start (ms) | Throughput | Peak RAM (MB) | Peak VRAM (MB) | Checksum |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **C#** | C# ORT GPU (IoBinding) | **35.99** | 1.00× (fastest) | 38.50 | 37.0 | 2,778.7 img/s | 963 | 826 | `top1=940,sum=-6.640` |
| 2 | **Python** | Python ORT GPU (IoBinding) | **41.88** | 1.16× | 42.70 | 34.2 | 2,387.9 img/s | 1221 | - | `top1=940,sum=-6.640` |
| 3 | **C#** | C# ORT GPU (HostCopy) | **49.28** | 1.37× | 50.32 | 292.3 | 2,029.0 img/s | 962 | 826 | `top1=940,sum=-6.640` |
| 4 | **Python** | Python ORT GPU (HostCopy) | **50.49** | 1.40× | 53.31 | 379.8 | 1,980.5 img/s | 1219 | - | `top1=940,sum=-6.640` |
| 5 | **Python** | Python PyTorch torch.compile | **101.05** | 2.81× | 108.24 | 3936.5 | 989.6 img/s | 1592 | 138 | `top1=940,sum=-6.640` |
| 6 | **Python** | Python PyTorch Eager (CUDA) | **126.44** | 3.51× | 128.02 | 225.0 | 790.9 img/s | 1346 | 66 | `top1=940,sum=-6.640` |

### `4A_vision_pure_b64_x10`

| Rank | Lang | Implementation | Median (ms) | Rel. | P95 (ms) | Cold Start (ms) | Throughput | Peak RAM (MB) | Peak VRAM (MB) | Checksum |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **Python** | Python PyTorch torch.compile | **52.86** | 1.00× (fastest) | 53.02 | 3664.3 | 12,107.5 img/s | 1861 | 377 | `top1_0=940,mean=-0.00672` |
| 2 | **Python** | Python ORT GPU (IoBinding) | **60.28** | 1.14× | 60.61 | 60.2 | 10,617.5 img/s | 1248 | - | `top1_0=940,mean=-0.00672` |
| 3 | **C#** | C# ORT GPU (IoBinding) | **60.33** | 1.14× | 60.55 | 60.3 | 10,608.1 img/s | 994 | 1440 | `top1_0=940,mean=-0.00672` |
| 4 | **Python** | Python PyTorch Eager (CUDA) | **64.07** | 1.21× | 64.32 | 87.0 | 9,989.2 img/s | 1369 | 452 | `top1_0=940,mean=-0.00672` |
| 5 | **C#** | C# ORT GPU (HostCopy) | **91.15** | 1.72× | 95.74 | 120.1 | 7,021.6 img/s | 994 | 1402 | `top1_0=940,mean=-0.00672` |
| 6 | **Python** | Python ORT GPU (HostCopy) | **119.33** | 2.26× | 130.38 | 125.8 | 5,363.4 img/s | 1248 | - | `top1_0=940,mean=-0.00672` |

### `4B_transformer_ort_b32_x20`

| Rank | Lang | Implementation | Median (ms) | Rel. | P95 (ms) | Cold Start (ms) | Throughput | Peak RAM (MB) | Peak VRAM (MB) | Checksum |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **C#** | C# ORT GPU (IoBinding) | **49.48** | 1.00× (fastest) | 49.86 | 49.9 | 12,934.3 seq/s | 1138 | 1686 | `mean=-0.00000` |
| 2 | **Python** | Python ORT GPU (IoBinding) | **49.86** | 1.01× | 50.24 | 49.9 | 12,835.4 seq/s | 1903 | - | `mean=-0.00000` |
| 3 | **Python** | Python ORT GPU (HostCopy) | **76.69** | 1.55× | 76.84 | 98.3 | 8,345.0 seq/s | 1903 | - | `mean=-0.00000` |
| 4 | **C#** | C# ORT GPU (HostCopy) | **76.77** | 1.55× | 78.30 | 171.0 | 8,336.2 seq/s | 1138 | 1680 | `mean=-0.00000` |

### `4C_e2e_serving_1thread`

| Rank | Lang | Implementation | Median (ms) | Rel. | P95 (ms) | Cold Start (ms) | Throughput | Peak RAM (MB) | Peak VRAM (MB) | Checksum |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **C#** | C# ArrayPool + ORT GPU (1T) | **129.26** | 1.00× (fastest) | 130.40 | 164.9 | 1,980.4 req/s | 1134 | 1408 | `idx=240640,prob=0.3850` |
| 2 | **Python** | Python NumPy + ORT GPU (1T) | **311.74** | 2.41× | 316.74 | 339.9 | 821.2 req/s | 1907 | - | `idx=240640,prob=0.3850` |

### `4C_e2e_serving_8threads`

| Rank | Lang | Implementation | Median (ms) | Rel. | P95 (ms) | Cold Start (ms) | Throughput | Peak RAM (MB) | Peak VRAM (MB) | Checksum |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **C#** | C# Parallel + ORT GPU (8T) | **40.13** | 1.00× (fastest) | 49.42 | 91.7 | 6,379.0 req/s | 1144 | 1552 | `idx=240640,prob=0.3850` |
| 2 | **Python** | Python NumPy + ORT GPU (8T) | **128.84** | 3.21× | 130.63 | 161.9 | 1,987.0 req/s | 1927 | - | `idx=240640,prob=0.3850` |

## Track5_GPU_Training

### `5A_convnet_dataloader_fp32`

| Rank | Lang | Implementation | Median (ms) | Rel. | P95 (ms) | Cold Start (ms) | Throughput | Peak RAM (MB) | Peak VRAM (MB) | Checksum |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **C#** | C# TorchSharp Eager (FP32, Par) | **744.48** | 1.00× (fastest) | 785.95 | 1258.9 | 8,596.6 img/s | 1223 | 1620 | `loss=0.0344` |
| 2 | **Python** | Python PyTorch Eager (FP32, 4W) | **748.22** | 1.01× | 799.31 | 1150.1 | 8,553.6 img/s | 1447 | 753 | `loss=0.1371` |

### `5A_minigpt_eager_fp32`

| Rank | Lang | Implementation | Median (ms) | Rel. | P95 (ms) | Cold Start (ms) | Throughput | Peak RAM (MB) | Peak VRAM (MB) | Checksum |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **Python** | Python PyTorch Eager (FP32) | **1238.69** | 1.00× (fastest) | 1240.13 | 1394.9 | 264,538.0 tok/s | 1530 | 2170 | `loss=8.0389` |
| 2 | **C#** | C# TorchSharp Eager (FP32) | **1251.23** | 1.01× | 1263.33 | 1304.3 | 261,886.9 tok/s | 1306 | 3076 | `loss=7.8598` |

### `5B_convnet_fullpower`

| Rank | Lang | Implementation | Median (ms) | Rel. | P95 (ms) | Cold Start (ms) | Throughput | Peak RAM (MB) | Peak VRAM (MB) | Checksum |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **C#** | C# TorchSharp (TF32+BF16) | **566.46** | 1.00× (fastest) | 596.33 | 881.3 | 11,298.3 img/s | 1593 | 3086 | `loss=0.0687` |
| 2 | **Python** | Python PyTorch compile+BF16 | **566.90** | 1.00× | 588.35 | 8261.8 | 11,289.5 img/s | 1934 | 658 | `loss=0.1567` |

### `5B_minigpt_fullpower`

| Rank | Lang | Implementation | Median (ms) | Rel. | P95 (ms) | Cold Start (ms) | Throughput | Peak RAM (MB) | Peak VRAM (MB) | Checksum |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **Python** | Python PyTorch compile+SDPA+BF16 | **455.16** | 1.00× (fastest) | 466.70 | 8921.0 | 719,916.7 tok/s | 1986 | 1505 | `loss=8.0388` |
| 2 | **C#** | C# TorchSharp (SDPA+TF32+BF16) | **936.74** | 2.06× | 949.10 | 890.8 | 349,808.5 tok/s | 1593 | 3104 | `loss=8.0419` |

## Head-to-Head Summary (Best Python vs Best C# per Workload)

| Track | Workload | Best Python | Py (ms) | Best C# | C# (ms) | Winner |
|---|---|---|---:|---|---:|---|
| Track1_CPU | `1A_ndjson_parse_agg` | Python orjson (Rust) | 269.84 | C# (JIT) Utf8JsonReader | 95.97 | **C# (2.81×)** |
| Track1_CPU | `1B_regex_log_extract` | Python stdlib re | 94.88 | C# (JIT) GenRegex ZeroAlloc | 17.02 | **C# (5.57×)** |
| Track1_CPU | `1C_rag_cosine_topk10` | Python NumPy (BLAS GEMM) | 32.71 | C# (JIT) CacheBlocked SIMD | 38.06 | **Python (1.16×)** |
| Track1_CPU | `1D_custom_tokenizer_vocab` | Python translate+split+Counter | 780.50 | C# (JIT) SearchValues+Span | 247.16 | **C# (3.16×)** |
| Track1_CPU | `1E_dijkstra_graph_csr` | Python Numba (@njit heap) | 48.44 | C# (JIT) Custom StructHeap | 41.58 | **C# (1.17×)** |
| Track1_CPU | `1F_concurrency_pipeline` | Python Numba (@njit prange) | 1.31 | C# (NativeAOT) Parallel.For (14T) | 1.41 | **Python (1.07×)** |
| Track2_GPU_Kernel | `2A_black_scholes_10M` | Python CuPy RawKernel (CUDA C) | 0.30 | C# ILGPU (O2+FastMath PTX) | 0.30 | **C# (1.02×)** |
| Track2_GPU_Kernel | `2B_conv2d_5x5_4k` | Python CuPy RawKernel (CUDA C) | 0.18 | C# ILGPU SharedMem Tiled | 0.33 | **Python (1.82×)** |
| Track2_GPU_Kernel | `2C_gpu_rag_cosine_200kx768` | Python PyTorch cuBLAS GEMM | 0.79 | C# TorchSharp cuBLAS GEMM | 0.77 | **C# (1.02×)** |
| Track3_GPU_Dispatch | `3A_tiny_launch_10k_steps` | Python PyTorch CUDA Graph | 16.73 | C# ILGPU CUDA (10k launches) | 25.84 | **Python (1.54×)** |
| Track4_GPU_Inference | `4A_vision_pure_b1_x100` | Python ORT GPU (IoBinding) | 41.88 | C# ORT GPU (IoBinding) | 35.99 | **C# (1.16×)** |
| Track4_GPU_Inference | `4A_vision_pure_b64_x10` | Python PyTorch torch.compile | 52.86 | C# ORT GPU (IoBinding) | 60.33 | **Python (1.14×)** |
| Track4_GPU_Inference | `4B_transformer_ort_b32_x20` | Python ORT GPU (IoBinding) | 49.86 | C# ORT GPU (IoBinding) | 49.48 | **C# (1.01×)** |
| Track4_GPU_Inference | `4C_e2e_serving_1thread` | Python NumPy + ORT GPU (1T) | 311.74 | C# ArrayPool + ORT GPU (1T) | 129.26 | **C# (2.41×)** |
| Track4_GPU_Inference | `4C_e2e_serving_8threads` | Python NumPy + ORT GPU (8T) | 128.84 | C# Parallel + ORT GPU (8T) | 40.13 | **C# (3.21×)** |
| Track5_GPU_Training | `5A_convnet_dataloader_fp32` | Python PyTorch Eager (FP32, 4W) | 748.22 | C# TorchSharp Eager (FP32, Par) | 744.48 | **C# (1.01×)** |
| Track5_GPU_Training | `5A_minigpt_eager_fp32` | Python PyTorch Eager (FP32) | 1238.69 | C# TorchSharp Eager (FP32) | 1251.23 | **Python (1.01×)** |
| Track5_GPU_Training | `5B_convnet_fullpower` | Python PyTorch compile+BF16 | 566.90 | C# TorchSharp (TF32+BF16) | 566.46 | **C# (1.00×)** |
| Track5_GPU_Training | `5B_minigpt_fullpower` | Python PyTorch compile+SDPA+BF16 | 455.16 | C# TorchSharp (SDPA+TF32+BF16) | 936.74 | **Python (2.06×)** |

## Code Conciseness (Non-blank, Non-comment LoC)

| Track | Python LoC | C# LoC |
|---|---:|---:|
| Track 1 (CPU) | 522 | 728 |
| Track 2 (GPU Kernel) | 445 | 371 |
| Track 3 (GPU Dispatch) | 156 | 96 |
| Track 4 (GPU Infer) | 335 | 300 |
| Track 5 (GPU Train) | 312 | 375 |

## Checksum Verification

All comparable Python and C# implementations matched within numerical tolerance.
