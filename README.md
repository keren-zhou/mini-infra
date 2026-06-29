# mini_infer

`mini_infer` 是一个使用 C++17 实现的自制轻量推理框架。项目以 PNNX 导出的 `.param` 计算图和 `.bin` 权重文件作为输入，在运行时解析模型结构、构建计算图、创建算子层，并按拓扑顺序完成前向推理。

当前仓库中已经放入了 ResNet18 和 YOLOv5 的示例模型文件，可以直接用于验证框架的图构建、算子执行和图像推理流程。

## 项目结构

```text
.
├── CMakeLists.txt
├── README.md
└── mini_infer
    ├── CMakeLists.txt
    ├── include              # 对外头文件：Tensor、RuntimeGraph、Layer、参数和状态定义
    ├── source               # 框架核心实现
    │   ├── layer            # 算子抽象类、算子工厂、具体算子实现
    │   ├── parser           # 表达式解析相关实现
    │   ├── runtime_ir.cpp   # 模型加载、计算图构建、拓扑排序和前向执行
    │   ├── runtime_op.cpp   # RuntimeOperator 输入输出 Tensor 初始化
    │   └── tensor.cpp       # Tensor 数据结构实现
    ├── model_file           # 示例模型、权重和测试图片
    ├── test                 # ResNet18、YOLOv5 推理测试
    └── main.cpp             # GoogleTest 入口
```

## 主要能力

- 读取 PNNX 导出的 `.param` 和 `.bin` 文件。
- 将 PNNX 图转换为框架内部的 `RuntimeGraph` 和 `RuntimeOperator`。
- 通过算子注册机制创建具体 `Layer`。
- 支持 Tensor 数据管理、参数解析、权重加载和拓扑顺序推理。
- 已包含常见算子实现：`Conv2d`、`Linear`、`ReLU`、`SiLU`、`MaxPool2d`、`AdaptiveAvgPool2d`、`Flatten`、`Softmax`、`Upsample`、`Cat`、`Expression`、`YOLO Detect` 等。
- 提供 ResNet18 分类和 YOLOv5 检测示例。

## 依赖环境

项目使用 CMake 构建，要求：

- C++17 编译器
- CMake 3.16+
- OpenCV
- OpenMP
- Armadillo
- BLAS
- LAPACK
- glog
- GoogleTest
- benchmark
- pthread，非 Windows 平台需要

macOS 可以参考：

```bash
brew install cmake opencv libomp armadillo glog googletest google-benchmark openblas lapack
```

Ubuntu / Debian 可以参考：

```bash
sudo apt update
sudo apt install -y cmake g++ libopencv-dev libarmadillo-dev libgoogle-glog-dev libgtest-dev libbenchmark-dev libblas-dev liblapack-dev
```

如果 CMake 提示找不到某个包，可以通过 `CMAKE_PREFIX_PATH` 指定安装路径。例如 Homebrew 在 Apple Silicon 上通常位于 `/opt/homebrew`：

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH=/opt/homebrew
```

## 编译

在项目根目录执行：

```bash
cmake -S . -B build
cmake --build build -j
```

编译完成后，可执行文件通常位于：

```text
build/mini_infer/mini_infer
```

## PNNX 模型导出

本项目读取的是 PNNX 格式的模型文件，运行时主要使用：

- `*.pnnx.param`：模型计算图结构
- `*.pnnx.bin`：模型权重数据

PNNX 的常见导出流程是：先将 PyTorch 模型导出为 TorchScript `.pt` 文件，再使用 `pnnx` 命令转换。

以 ResNet18 为例：

```python
import torch
import torchvision.models as models

net = models.resnet18(pretrained=True)
net = net.eval()

x = torch.rand(1, 3, 224, 224)
mod = torch.jit.trace(net, x)
mod.save("resnet18.pt")
```

然后执行：

```bash
pnnx resnet18.pt inputshape=[1,3,224,224]
```

转换完成后通常会生成多种文件，其中本项目只需要：

```text
resnet18.pnnx.param
resnet18.pnnx.bin
```

把这两个文件放到 `mini_infer/model_file` 下，并在测试代码或自己的推理代码中传入对应路径即可：

```cpp
RuntimeGraph graph(
    "mini_infer/model_file/resnet18.pnnx.param",
    "mini_infer/model_file/resnet18.pnnx.bin");
```

YOLOv5 这类模型中有些模块适合保留为一个整体算子，可以通过 `moduleop` 指定。示例：

```bash
pnnx yolov5s.pt inputshape=[1,3,640,640] inputshape2=[1,3,320,320] device=cpu moduleop=models.common.Focus,models.yolo.Detect
```

如果导出的 `.param` 中出现了框架暂未实现的算子，需要在 `mini_infer/source/layer/details` 中补充对应 `Layer`，并用 `LayerRegistererWrapper` 注册该 PNNX 算子类型。

## 运行示例

在项目根目录运行：

```bash
./build/mini_infer/mini_infer
```

程序入口是 `mini_infer/main.cpp`，内部使用 GoogleTest 执行 `mini_infer/test` 下的示例用例：

- `test_resnet.cpp`：读取 `resnet18_batch1.pnnx.param` 和 `resnet18_batch1.pnnx.bin`，对测试图片做分类推理。
- `test_yolov5.cpp`：读取 `yolov5s.pnnx.param` 和 `yolov5s.pnnx.bin`，对测试图片做目标检测，并输出检测结果图片。

也可以只运行指定测试：

```bash
./build/mini_infer/mini_infer --gtest_filter=test_network.resnet1
./build/mini_infer/mini_infer --gtest_filter=test_network.yolov5
```

YOLOv5 示例会在当前运行目录下生成类似 `output0.jpg` 的结果图片。

## 推理执行流程

框架的主要执行入口是 `RuntimeGraph`：

```cpp
RuntimeGraph graph(param_path, bin_path);
graph.Build("pnnx_input_0", "pnnx_output_0");
auto outputs = graph.Forward(inputs, true);
```

整体流程如下：

1. `RuntimeGraph` 保存模型结构文件路径和权重文件路径。
2. `Build()` 首次执行时调用 `Init()`，通过 PNNX 加载 `.param` 和 `.bin`。
3. `Init()` 遍历 PNNX 中的每个算子，转换为内部 `RuntimeOperator`，并解析输入、输出、参数和权重。
4. `Build()` 根据输出关系连接计算图节点，跳过 `pnnx.Input` / `pnnx.Output`，为其他节点通过 `LayerRegisterer` 创建对应 `Layer`。
5. 初始化每个节点的输入输出 Tensor 存储空间。
6. 从输入节点开始构建拓扑执行队列。
7. `Forward()` 按拓扑顺序执行：
   - `pnnx.Input` 将外部输入 Tensor 传给后续节点；
   - 普通算子调用对应 `Layer::Forward()`；
   - `pnnx.Output` 收集最终输出；
   - 每个节点执行完成后，通过 `ProbeNextLayer()` 将输出 Tensor 传递给后继节点。
8. 返回输出节点对应的 Tensor 列表。

## 添加新算子

新增算子时通常需要：

1. 在 `mini_infer/source/layer/details` 中实现新的 `Layer` 子类。
2. 实现参数解析和 `Forward()` 逻辑。
3. 使用 `LayerRegistererWrapper` 注册 PNNX 算子类型名称。
4. 确认 `.param` 文件中的算子类型名称和注册名称一致。

示例注册形式：

```cpp
LayerRegistererWrapper kReluGetInstance("nn.ReLU", ReluLayer::GetInstance);
```

## 模型文件说明

示例模型和图片位于 `mini_infer/model_file`：

- `resnet18_batch1.pnnx.param`
- `resnet18_batch1.pnnx.bin`
- `yolov5s.pnnx.param`
- `yolov5s.pnnx.bin`
- `car.jpg`
- `bus.jpg`
- `31.jpg`

路径在测试代码中按项目根目录相对路径书写，因此建议从项目根目录运行可执行文件。
