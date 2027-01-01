# 4070 Ti Super 精简项目 (slim-4070-ti-super 分支)

## Context

用户的显卡是 RTX 4070 Ti Super (Ada Lovelace, **sm_89**, 16GB 显存),Windows 11。
Strata 项目支持 NVIDIA/AMD/Intel/Apple 多后端和多代 NVIDIA 架构,大量代码与该卡无关。
目标:在新 git 分支 `slim-4070-ti-super` 上剔除**肯定无关**的部分,得到一份面向 4 系列显卡的精简项目,**且必须能编译通过**(本机已有 CUDA 13.4 + CMake 3.27 + VS2022,可直接验证)。

用户已确认:
- 产出位置:当前仓库新分支 `slim-4070-ti-super`
- 剔除范围:AMD/Intel/Apple 后端 + 非 sm_89 的 NVIDIA 架构代码(模型家族全部保留,非 Windows 安装路径保留)
- 验证要求:必须能编译

## 关键事实(调查结论)

- 引擎后端在 `engine/cmake/backends/` 按 CMake 选项切换:`STRATA_ENABLE_CUDA` / `STRATA_ENABLE_HIP` / `STRATA_ENABLE_SYCL`(独立工程 `engine/sycl/`)/ Metal(独立工程 `engine/metal/`)。
- `engine/CMakePresets.json` 的 `cuda-compile` preset 当前架构为 `86-real;89-real;89-virtual`,是现成的编译验证入口。
- CUDA 13 已删除 sm_60/sm_70 支持(`cmake/backends/cuda.cmake` 注释确认),`STRATA_EXPERIMENTAL_SM60` 实验选项在 CUDA 13 下本就不可用。
- `engine/src/kernels/cuda/ad102_qsa.cuh` 是 **Ada (sm_89, AD102 = 4070 Ti Super 同款核心)** 专用优化路径——**保留**。
- Blackwell 专用代码(sm_120)由 `STRATA_BW_Q4_BUILD`(默认 OFF)、`STRATA_SM120_QWEN4_OPS` 等开关和独立文件构成,可整体剔除。
- 共享源码中有 341 个文件带 `STRATA_USE_HIP`/`__HIPCC__` 围栏、177 个文件带 `__CUDA_ARCH__` 分支。CUDA-only 构建下这些围栏预处理后为空,**不影响编译**;逐文件深挖删除风险高、收益低,本次不做(见"边界")。

## Phase 0 — 建分支

```
git checkout -b slim-4070-ti-super
```

## Phase 1 — 剔除非 NVIDIA 后端(AMD HIP / Intel SYCL / Apple Metal)

**整目录删除:**
- `engine/sycl/`(Intel Arc 独立工程,14M)
- `engine/metal/`(Apple Metal 独立工程,6.3M)
- `engine/src/backends/hip/`、`engine/tests/hip/`
- `terminal/tools/hip/`(含 gfx1030 rocBLAS 表等)

**HIP 专用内核文件删除**(共享 .cu 中引用它们的 `#ifdef STRATA_USE_HIP` include 行一并删除):
- `engine/src/kernels/cuda/gfx906_hc_dec.cuh`、`dense_wmma_exact_hip.cuh`、`moe_wmma_kq_exact_hip.huh`、`mla_latent_attn_wmma.inc`
- 引用方:`dense_i8_tc.cu`、`fused_gr.cu`、`iq_kernels.cu`、`mla_latent_attn.cu`(只删被围栏的 include 与 HIP 分支,不动 CUDA 路径)

**CMake 改造:**
- `engine/CMakeLists.txt`:删除 `STRATA_ENABLE_HIP`、`STRATA_HIP_GFX906`、`STRATA_ENABLE_SYCL` 选项及全部分支(约 31 处引用),CUDA 成为唯一后端
- `engine/cmake/backends/cuda.cmake`、`engine/cmake/strata_gpu_engine.cmake`、`engine/cmake/backends/cpu.cmake`:删除 HIP/SYCL 相关逻辑
- `engine/CMakePresets.json`:删除 `hip-compile` preset

**工具与 CI:**
- `tools/check`:删除 `hip-compile`、`cmake-metal` 两个步骤及其函数/超时表条目
- `.github/workflows/`(如 `backends.yml`):删除 HIP/Metal/SYCL 编译 job

**文档删除**(并修复残留链接,用 `tools/check_links.py` 验证):
- `docs/AMD_HIP.md`、`docs/AMD_HIP_PERFORMANCE.md`、`docs/INTEL.md`、`docs/INTEL_ARC.md`、`docs/INTEL_INT8_EXPERTS.md`、`docs/MAC.md`、`docs/DEEPSEEK_MAC.md`
- `README.md`、`docs/AI_REFERENCE.md`、`AGENTS.md` 中指向上述文档和 AMD/Intel/Mac 安装的段落做最小化改写(说明本分支仅支持 NVIDIA CUDA)

**Terminal 独立测试/工具删除**(仅独立文件,不改共享 CLI 代码):
- `terminal/tools/`:`test_setup_amd.py`、`test_setup_mac.py`、`test_setup_qwen4_mac.py`、`test_setup_sycl.py`、`test_setup_update_sycl_version.py`、`test_sycl_build_guard.py`、`test_build_sycl_windows.py`、`test_hip_linux_rocm10_packaging.py`、`test_mac_build_engine_shape.py`、`test_metal_g13_index_pattern.py`、`test_windows_amd_gpu.py`、`test_windows_intel_arch_0178.py`、`test_linux_intel_arch_0178.py`、`check_hip_spills.py`、`hip_spill_baseline.json`
- `tools/`:`test_sycl_build_geometry.py`
- `terminal/tests/terminal/`:`test_amd_*`、`test_arc_*`、metal/hip 相关约 24 个文件

## Phase 2 — 剔除非 sm_89 的 NVIDIA 架构代码

**DGX Spark (GB10, sm_100/121):**
- `engine/spark/`、`terminal/tools/dgx_bench.py`、`docs/DGX_SPARK_LINUX.md`

**Pascal/Volta 实验路径 (sm_60/70):**
- `cmake/backends/cuda.cmake`:`STRATA_EXPERIMENTAL_SM60` 选项及 sm_60/70 校验分支(CUDA 13 本就不支持)
- 共享内核中为 sm_60 加的 `__dp4a` 守卫(近期提交 d33650a2c、80f042165 所改处):恢复为无守卫或按 sm_75+ 处理

**Blackwell sm_120 专用代码:**
- CMake:`STRATA_BW_Q4_BUILD`、`STRATA_SM120_QWEN4_OPS` 选项及架构扫描分支(`cuda.cmake`、`CMakeLists.txt`)
- 独立文件:`engine/src/kernels/cuda/qwen4_sm120_ops.cu`、`engine/include/strata/cuda/sm120/`、`sm120_v3/`、`blackwell_sm120_common.cuh`、`ink_sm120_table.hpp`、`sm120_fill_stats.hpp`、`sm120_series.hpp`
- 引用清理(逐处删除 sm_120 运行时分支,保留通用路径):`src/core/nv_defaults.cpp`、`src/core/verify.cpp`、`src/program/generate.cpp`、`src/prefill/moe_fused_iq.cu`、`src/kernels/cuda/{dflash2,fused_gr,verify_kernels}.cu`、`moe_tc_kq_w64.cuh`、`include/strata/core/{bw_dense_defaults,nv_defaults,nv8211}.hpp`
- 测试:`ink_sm120_table_test`、`ink_sm120a_cmake` 及 `tests/`、`bench/` 中 sm120 专用文件(约 36 处引用中仅删专用文件,共享文件中按设备属性门控的表数据保留)
- 工具:`tools/sm120_verify/`

**构建架构收敛到 sm_89:**
- `engine/CMakePresets.json` `cuda-compile`:`CMAKE_CUDA_ARCHITECTURES` 改为 `89-real`
- `cmake/backends/cuda.cmake`:默认架构从 120 改为 89,警告文案相应更新

**保留(明确边界):**
- `ad102_qsa.cuh` — 正是 4070 Ti Super (AD102/sm_89) 的优化路径
- 共享内核里的 `__CUDA_ARCH__` 多架构分支(75/80/86/90 等):只编 89 时 nvcc 自动预处理掉,逐文件删除 177 个文件收益为零、破坏编译风险高
- 共享源码里的 `STRATA_USE_HIP`/`__HIPCC__` 围栏(341 个文件):CUDA-only 构建下为空代码,不影响编译;深挖删除留作后续
- Terminal CLI 中的 AMD/Intel 选择代码路径:在 NVIDIA 机器上是死分支,Python 无编译门槛,本次不改(避免大范围重构)
- 全部模型家族(q4_lite、nemochonk、hy4、dsv41、glimmer、ling32、inkling2 等)

## Phase 3 — 收尾一致性

- `AGENTS.md`、`README.md`、`validators.toml`、`tools/check` 步骤清单:更新为"仅 CUDA/sm_89"的事实描述
- `tools/check_links.py` 全量跑一遍,修复断链

## 验证(必须全绿)

1. **CUDA 编译(核心门槛)**:
   ```
   cmake --preset cuda-compile        # 在 engine/ 下,架构已收敛为 89-real
   cmake --build --preset cuda-compile
   ```
   本机 CUDA 13.4 已就位;编译 + 链接 `strata` 目标通过即达标。
2. **CPU 快速检查**:`cmake --preset cpu-check` configure + build + ctest(验证共享 C++ 未破坏)。
3. **Python 侧**:`python tools/check --only py-tests`、`--only py-tools`(验证删除测试文件后无残留引用);`python tools/check_links.py` 验证文档链接。
4. 若时间允许,`python tools/check --list` 核对剩余步骤均适用于本分支。

## 风险与对策

- **sm_120 引用清理是最 invasive 的部分**(`nv_defaults.cpp`、`generate.cpp` 等核心文件):逐处小步删除,每删一组就跑一次 cuda-compile,编译是硬门槛。
- HIP 围栏文件(`*_hip.cuh` 等)被共享 .cu 引用:只删被 `#ifdef` 围栏的 include 行,删完立即编译验证。
- 文档删除引发断链:`check_links.py` 兜底。
- 分支策略:所有改动在 `slim-4070-ti-super` 分支,main 保持完整;分 Phase 提交,便于回退。