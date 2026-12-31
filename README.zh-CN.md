# Pi3D (`Pi3D.cpp`)

[English](README.md) · [下载](https://github.com/AIGCPP/Pi3D.cpp/releases) · [接入指南](docs/integration.md) · [C API](docs/c-api.md) · [服务协议](docs/server-protocol.md)

从一张 PNG 或 JPEG 重建单个主体，导出带 PBR 贴图的 Y 轴向上 GLB。引擎在本机 NVIDIA 显卡上运行，不依赖 Python、PyTorch 或 ComfyUI 服务。

## 能力

- 支持 512、1024 网格分辨率，输出 1024、2048、4096 像素的基础色、遮蔽/粗糙度/金属度和切线空间法线贴图。
- 可用透明通道或 BiRefNet 抠图，另存 768 × 768 预览图。保存中间结果后可固定形状重绘材质。
- 单次任务用 `pi3d`，托管子进程用 `pi3d-server`，进程内调用用 `libpi3d.so.1`。**0.1.1** 保持 ABI 1 和协议 2。

## 后端与发布包

从[同一版本](https://github.com/AIGCPP/Pi3D.cpp/releases/tag/v0.1.1)下载 Linux x86-64 压缩包和 `SHA256SUMS`。根据驱动选 `cu12` 或 `cu13`。默认包含 CUDA 运行库和 cuBLAS；只有系统已提供匹配的库时才选 `-system-cuda`。两种包都不含权重。

```sh
name=pi3d-0.1.1-linux-cu13-x86_64
awk -v file="$name.tar.gz" '$2 == file' SHA256SUMS | sha256sum -c - &&
  tar -xzf "$name.tar.gz" && export PI3D="$PWD/$name"
"$PI3D/bin/pi3d" probe
```

保持 `bin/` 和 `lib/` 的相对位置。按[权重清单](docs/integration.md#model-files)准备 `models/`，输出文件和中间结果目录需使用新路径：

```sh
"$PI3D/bin/pi3d" image trellis models input.png scene.glb --preview render.png --stages shape --seed 42
"$PI3D/bin/pi3d" paint trellis models input.png shape repaint.glb --texture 1024 --seed 7
```

换用 Pixal3D 时将 `trellis` 改为 `pixal`。`pi3d --help` 列出参数。`--vram-mib` 限制引擎分配，不包含 CUDA 上下文、库开销和其他程序。

## 性能

[建模时间与显存峰值](docs/integration.md#performance) · [复现实测](bench/README.md)。耗时和显存随几何复杂度变化。

## 文档

| 目标 | 入口 |
| --- | --- |
| 集成到启动器、选包、配置权重 | [接入指南](docs/integration.md) |
| 托管子进程、进度、错误与取消 | [服务协议](docs/server-protocol.md) · [调用示例](tests/server/protocol.py) |
| 嵌入共享库 | [C API](docs/c-api.md) · [公开头文件](include/pi3d/pi3d.h) · [最小示例](examples/c/minimal.c) · [独立 CMake 工程](examples/consumer-cmake/) |
| 修改引擎 | [架构](ARCHITECTURE.md) · [贡献指南](CONTRIBUTING.md) |

## 从源码构建

需要 CMake 3.28+、Ninja、C++20 编译器、带 cuBLAS 的 CUDA、pkg-config、libpng、libturbojpeg 3+ 共享库和 nlohmann/json 3.10+。测试需要 Python 3。CMake 拉取固定版本的 meshoptimizer 与 xatlas。`dev` 默认面向计算能力 8.9，其他显卡请覆盖 `CMAKE_CUDA_ARCHITECTURES`。

```sh
cmake --preset dev
cmake --build --preset dev
ctest --preset dev -L cpu
build/dev/pi3d probe
```

发布构建见[贡献指南](CONTRIBUTING.md#build-and-test)和[构建工作流](.github/workflows/build.yml)。

## 支持的模型

TRELLIS.2 和 Pixal3D 使用 INT8 ConvRot 扩散权重、DINOv3 特征和 BF16 形状与材质解码器。Pixal3D 还需要 MoGe。仅修改文件名不能使其他权重兼容，详见[文件布局和路径覆盖](docs/integration.md#model-files)。

## 社区与贡献

[报告可复现问题](https://github.com/AIGCPP/Pi3D.cpp/issues)或参阅[贡献指南](CONTRIBUTING.md)。请提供构建版本、显卡、输入设置和有权分享的案例，不上传权重或私人项目数据。

## 许可

[Apache-2.0](LICENSE)。另见 [NOTICE](NOTICE) 和[第三方许可](THIRD_PARTY_NOTICES.md)。模型权重适用各自的许可。
