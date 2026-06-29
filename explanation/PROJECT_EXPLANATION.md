# mini_infer 项目详细讲解

这份文档用于从源码角度讲解 `mini_infer`。它和 `README.md` 的侧重点不同：`README.md` 更偏使用说明，这里更偏“项目是怎么设计的、推理流程是怎么跑起来的、后续应该从哪里读代码和扩展”。

## 1. 项目定位

`mini_infer` 是一个 C++17 实现的轻量推理框架。它不负责训练模型，而是负责读取已经导出的模型结构和权重，然后在 C++ 侧完成前向推理。

项目当前使用 PNNX 作为模型导出和中间表示来源。也就是说，模型通常先从 PyTorch 导出为 TorchScript `.pt`，再通过 PNNX 转换成：

- `*.pnnx.param`：模型结构文件，描述每个算子、节点连接关系、参数等。
- `*.pnnx.bin`：权重文件，保存卷积核、全连接权重、YOLO anchor/stride 等二进制数据。

框架运行时读取这两个文件，将 PNNX 图转换成自己的运行时计算图，然后按照拓扑顺序执行每一个算子。

## 2. 项目整体结构

```text
mini_infer
├── CMakeLists.txt
├── main.cpp
├── include
│   ├── data                  # Tensor 和数据加载相关定义
│   ├── layer                 # Layer 抽象类、参数层、算子工厂
│   ├── parser                # 表达式解析
│   ├── runtime               # RuntimeGraph、RuntimeOperator、参数、权重等
│   └── status_code.hpp       # 推理状态码和参数解析状态码
├── source
│   ├── layer
│   │   ├── abstract          # Layer 基类和工厂实现
│   │   └── details           # 具体算子实现
│   ├── parser
│   ├── ir.cpp                # PNNX IR 相关实现
│   ├── runtime_ir.cpp        # 计算图加载、构建和前向推理核心
│   ├── runtime_op.cpp        # RuntimeOperator 输入输出 Tensor 初始化
│   ├── runtime_attr.cpp      # 权重属性处理
│   ├── tensor.cpp
│   └── tensor_utils.cpp
├── model_file                # 示例模型、权重和图片
├── test                      # ResNet18 和 YOLOv5 示例
└── log
```

最核心的代码阅读顺序建议是：

1. `include/runtime/runtime_ir.hpp`
2. `source/runtime_ir.cpp`
3. `include/runtime/runtime_op.hpp`
4. `source/runtime_op.cpp`
5. `include/layer/abstract/layer.hpp`
6. `source/layer/abstract/layer.cpp`
7. `include/layer/abstract/layer_factory.hpp`
8. `source/layer/abstract/layer_factory.cpp`
9. `source/layer/details` 下的具体算子

## 3. 一句话架构

项目的主线可以概括为：

```text
PNNX param/bin
    -> pnnx::Graph
    -> RuntimeGraph
    -> RuntimeOperator 列表
    -> Layer 工厂创建具体算子
    -> 初始化 Tensor 输入输出空间
    -> 拓扑排序
    -> Forward 按顺序执行
    -> 输出 Tensor
```

其中：

- `RuntimeGraph` 是整张计算图。
- `RuntimeOperator` 是图里的一个节点。
- `Layer` 是真正执行计算的算子对象。
- `Tensor<float>` 是数据载体。
- `RuntimeParameter` 保存算子的普通参数。
- `RuntimeAttribute` 保存算子的权重属性。

## 4. 核心数据结构

### 4.1 Tensor

`Tensor<float>` 是项目内部最基础的数据结构，定义在：

```text
mini_infer/include/data/tensor.hpp
mini_infer/source/tensor.cpp
```

它底层使用 Armadillo 的 `arma::fcube` 保存数据。可以简单理解为一个三维张量：

```text
channels x rows x cols
```

项目里没有把 batch 维度直接放进单个 `Tensor` 里，而是通常用：

```cpp
std::vector<std::shared_ptr<Tensor<float>>>
```

来表示一个 batch。也就是说，batch size 为 4 时，输入通常是 4 个 `Tensor<float>`。

`Tensor` 提供的能力包括：

- 创建一维、二维、三维张量。
- 读取 `channels()`、`rows()`、`cols()`、`size()`。
- 通过 `slice(channel)` 访问某个通道。
- 通过 `at(channel, row, col)` 访问具体元素。
- `Reshape()`、`Flatten()`、`Padding()` 等形状操作。
- `Fill()`、`Ones()`、`Rand()` 等初始化操作。

### 4.2 RuntimeOperand

`RuntimeOperand` 可以理解成节点之间传递的数据边。一个算子的输入输出不是直接裸传 Tensor，而是封装在 Operand 里。

它主要保存：

- operand 名称。
- 数据类型。
- shape 信息。
- 实际数据 `datas`，也就是 batch 级别的 Tensor 列表。

在图中，一个 `RuntimeOperator` 的输入会保存多个 `RuntimeOperand`，输出通常保存一个 `RuntimeOperand`。

### 4.3 RuntimeOperator

`RuntimeOperator` 是计算图中的节点，定义在：

```text
mini_infer/include/runtime/runtime_op.hpp
```

它主要包含：

```cpp
struct RuntimeOperator {
  bool has_forward;
  std::string name;
  std::string type;
  std::shared_ptr<Layer> layer;

  std::vector<std::string> output_names;
  std::shared_ptr<RuntimeOperand> output_operands;

  std::map<std::string, std::shared_ptr<RuntimeOperand>> input_operands;
  std::vector<std::shared_ptr<RuntimeOperand>> input_operands_seq;
  std::map<std::string, std::shared_ptr<RuntimeOperator>> output_operators;

  std::map<std::string, std::shared_ptr<RuntimeParameter>> params;
  std::map<std::string, std::shared_ptr<RuntimeAttribute>> attribute;
};
```

几个字段的含义：

- `name`：节点名，比如 PNNX 图里的某个 operator 名称。
- `type`：节点类型，比如 `nn.Conv2d`、`nn.ReLU`、`pnnx.Input`。
- `layer`：真正执行该节点计算的 Layer 对象。
- `input_operands`：输入边，按来源节点名索引。
- `input_operands_seq`：输入边的顺序版本，用于保持输入顺序。
- `output_operands`：输出数据。
- `output_names`：后继节点名称。
- `output_operators`：后继节点对象。
- `params`：普通参数，比如 stride、padding、dim 等。
- `attribute`：权重属性，比如卷积核、bias、YOLO anchor 等。

### 4.4 RuntimeParameter

`RuntimeParameter` 用于保存 `.param` 文件中的普通参数。它支持：

- `int`
- `float`
- `string`
- `bool`
- `int array`
- `float array`
- `string array`

例如卷积算子里的 kernel size、stride、padding、groups 等，就适合放在 `RuntimeParameter` 体系里。

### 4.5 RuntimeAttribute

`RuntimeAttribute` 用于保存权重数据，定义在：

```text
mini_infer/include/runtime/runtime_attr.hpp
mini_infer/source/runtime_attr.cpp
```

它主要包含：

- `weight_data`：原始二进制权重。
- `shape`：权重形状。
- `type`：权重数据类型。

读取权重时会调用：

```cpp
attr->get<float>();
```

当前项目主要支持 `float32` 权重。

## 5. RuntimeGraph 生命周期

`RuntimeGraph` 是整个项目最重要的类，定义在：

```text
mini_infer/include/runtime/runtime_ir.hpp
mini_infer/source/runtime_ir.cpp
```

典型使用方式：

```cpp
RuntimeGraph graph(param_path, bin_path);
graph.Build("pnnx_input_0", "pnnx_output_0");
auto outputs = graph.Forward(inputs, true);
```

它的生命周期可以分成三个阶段：

1. 保存模型路径。
2. 构建计算图。
3. 执行前向推理。

### 5.1 构造阶段

构造函数只保存两个路径：

```cpp
RuntimeGraph::RuntimeGraph(std::string param_path, std::string bin_path)
    : param_path_(std::move(param_path)), bin_path_(std::move(bin_path)) {}
```

此时还没有真正加载模型。

### 5.2 Init 阶段

`Build()` 首次执行时，如果图还处于 `NeedInit` 状态，会先调用 `Init()`。

`Init()` 做的事情：

1. 检查 `.param` 和 `.bin` 路径是否为空。
2. 创建 `pnnx::Graph`。
3. 调用 `graph_->load(param_path_, bin_path_)` 加载模型。
4. 遍历 PNNX 中的所有 operator。
5. 为每个 PNNX operator 创建一个 `RuntimeOperator`。
6. 解析输入 operand。
7. 解析输出连接关系。
8. 解析参数 `params`。
9. 解析权重 `attrs`。
10. 保存到 `operators_` 和 `operators_maps_`。

此时项目已经从 PNNX 图转换成自己的 Runtime 图节点列表，但节点之间还没有完全建立好后继对象关系，也还没有创建具体 Layer。

### 5.3 Build 阶段

`Build(input_name, output_name)` 是计算图真正准备执行的阶段。

它主要做以下工作：

#### 1. 建立节点连接关系

每个 `RuntimeOperator` 在 `Init()` 阶段已经保存了 `output_names`。`Build()` 会根据这些名字，从 `operators_maps_` 里找到真正的后继节点对象，然后填入：

```cpp
current_op->output_operators
```

这样字符串级别的连接关系就变成了指针级别的图结构。

#### 2. 为每个计算节点创建 Layer

`pnnx.Input` 和 `pnnx.Output` 是特殊节点，不需要具体计算层。其他节点会调用：

```cpp
RuntimeGraph::CreateLayer(kOperator)
```

然后内部通过：

```cpp
LayerRegisterer::CreateLayer(op)
```

找到对应算子的创建函数。

创建完成后，会将 Layer 绑定回当前 operator：

```cpp
kOperator->layer = layer;
layer->set_runtime_operator(kOperator);
```

这样 Layer 在执行时就可以拿到自己的输入、输出、参数和权重。

#### 3. 初始化输入输出 Tensor 空间

项目调用：

```cpp
RuntimeOperatorUtils::InitOperatorInput(operators_);
RuntimeOperatorUtils::InitOperatorOutput(graph_->ops, operators_);
```

这一步会根据 PNNX operand 的 shape 创建或检查 Tensor 空间。

当前项目支持的 shape 主要是：

- 2 维
- 3 维
- 4 维

并且目前不支持动态 batch：

```cpp
CHECK(batch >= 0) << "Dynamic batch size is not supported!";
```

#### 4. 构建拓扑顺序

项目从输入节点开始做 DFS，并通过 `ReverseTopo()` 构建拓扑队列：

```cpp
this->ReverseTopo(op);
std::reverse(topo_operators_.begin(), topo_operators_.end());
```

最终 `topo_operators_` 中保存的就是推理时的执行顺序。

#### 5. 标记图构建完成

最后：

```cpp
graph_state_ = GraphState::Complete;
input_name_ = input_name;
output_name_ = output_name;
```

并释放 PNNX 原始图：

```cpp
graph_.reset();
graph_ = nullptr;
```

这说明真正推理时依赖的是项目自己的 RuntimeGraph，而不是继续依赖 PNNX 的图对象。

## 6. Forward 推理流程

`Forward()` 是推理执行入口：

```cpp
std::vector<std::shared_ptr<Tensor<float>>> RuntimeGraph::Forward(
    const std::vector<std::shared_ptr<Tensor<float>>>& inputs, bool debug)
```

整体流程：

1. 检查图是否已经 Build 完成。
2. 清空每个节点的 `has_forward` 标记。
3. 按 `topo_operators_` 顺序遍历每个节点。
4. 如果是 `pnnx.Input`，把外部输入 Tensor 传给后继节点。
5. 如果是普通算子，调用该节点对应的 `Layer::Forward()`。
6. 如果是 `pnnx.Output`，收集最终输出。
7. 每个节点执行后，用 `ProbeNextLayer()` 把输出传给后继节点。
8. 返回指定输出节点的 Tensor 数据。

可以用下面的伪流程理解：

```text
for op in topo_operators:
    if op.type == "pnnx.Input":
        ProbeNextLayer(op, user_inputs)
    elif op.type == "pnnx.Output":
        op.output_operands = op.input_operands_seq.front()
    else:
        op.layer.Forward()
        ProbeNextLayer(op, op.output_operands.datas)

return output_op.output_operands.datas
```

### 6.1 ProbeNextLayer 的作用

`ProbeNextLayer()` 是数据流转的关键函数。

当前节点计算出 `layer_output_datas` 后，它会遍历当前节点的所有后继节点，然后找到后继节点中来自当前节点的输入 operand，把当前输出 Tensor 填进去。

也就是说，它负责做：

```text
current_op.output -> next_op.input
```

这一步让不同算子之间真正连成了数据流。

## 7. Layer 设计

`Layer` 是所有具体算子的基类，定义在：

```text
mini_infer/include/layer/abstract/layer.hpp
mini_infer/source/layer/abstract/layer.cpp
```

它有两个主要的 `Forward()`：

```cpp
virtual InferStatus Forward(
    const std::vector<std::shared_ptr<Tensor<float>>>& inputs,
    std::vector<std::shared_ptr<Tensor<float>>>& outputs);

virtual InferStatus Forward();
```

第一个是具体算子真正应该实现的计算接口。

第二个是无参版本，它会从当前绑定的 `RuntimeOperator` 里取出输入 Tensor 和输出 Tensor，然后再调用第一个有参版本。

流程大概是：

```text
Layer::Forward()
    -> runtime_operator.lock()
    -> 收集 input_operands_seq 中的 Tensor
    -> 取得 output_operands 中的 Tensor
    -> 调用具体算子的 Forward(inputs, outputs)
```

这样的设计让 `RuntimeGraph::Forward()` 不需要关心每种算子的具体输入输出细节，只要调用：

```cpp
current_op->layer->Forward();
```

即可。

## 8. 算子注册机制

项目使用一个全局注册表把 PNNX 算子类型映射到具体 Layer 创建函数。

注册核心在：

```text
mini_infer/include/layer/abstract/layer_factory.hpp
mini_infer/source/layer/abstract/layer_factory.cpp
```

注册表类型是：

```cpp
typedef std::map<std::string, Creator> CreateRegistry;
```

其中 key 是 PNNX 算子类型字符串，比如：

```text
nn.Conv2d
nn.ReLU
torch.flatten
models.yolo.Detect
```

value 是创建该 Layer 的函数。

具体算子文件里通常会有类似这样的静态注册代码：

```cpp
LayerRegistererWrapper kReluGetInstance("nn.ReLU", ReluLayer::GetInstance);
```

程序启动时，静态对象构造，自动调用：

```cpp
LayerRegisterer::RegisterCreator(layer_type, creator);
```

这样 `Build()` 阶段遇到 `nn.ReLU` 时，就能找到 `ReluLayer::GetInstance` 来创建具体对象。

## 9. 具体算子实现

具体算子都在：

```text
mini_infer/source/layer/details
```

当前包含：

- `convolution`：卷积层。
- `linear`：全连接层。
- `relu`：ReLU 激活。
- `silu`：SiLU 激活。
- `maxpooling`：最大池化。
- `adaptive_avgpooling`：自适应平均池化。
- `flatten`：展平。
- `softmax`：Softmax。
- `cat`：张量拼接。
- `upsample`：上采样。
- `expression`：PNNX 表达式算子。
- `yolo_detect`：YOLOv5 Detect 头。

### 9.1 卷积层

卷积层实现位于：

```text
mini_infer/source/layer/details/convolution.cpp
```

它支持：

- padding
- stride
- groups
- bias

卷积实现核心是 `Im2Col + GEMM` 思路：

1. 先把输入局部区域展开为矩阵。
2. 把卷积核也整理成矩阵。
3. 用矩阵乘法完成卷积计算。
4. 如果有 bias，再加 bias。

这种实现方式比较适合教学和自制框架，因为逻辑清晰，也能利用 Armadillo / BLAS 的矩阵计算能力。

### 9.2 YOLO Detect

YOLO Detect 实现位于：

```text
mini_infer/source/layer/details/yolo_detect.cpp
```

它不是一个普通单输入单输出的小算子，而是 YOLOv5 检测头的整体处理。

大致流程：

1. 按 stage 拆分输入特征。
2. 每个 stage 先经过对应的卷积层。
3. 将输出 reshape 成 anchor 和类别维度。
4. 对输出做 sigmoid。
5. 根据 grid、stride、anchor grid 解码 bbox。
6. 将多个 stage 的结果拼接成最终输出。

这部分和普通分类网络不同，包含了检测模型后处理前的一些结构化解码逻辑。

## 10. 示例流程

### 10.1 ResNet18

ResNet18 示例在：

```text
mini_infer/test/test_resnet.cpp
```

流程：

1. 读取 `resnet18_batch1.pnnx.param` 和 `resnet18_batch1.pnnx.bin`。
2. 构建 `RuntimeGraph`。
3. 调用 `Build("pnnx_input_0", "pnnx_output_0")`。
4. 用 OpenCV 读取图片。
5. resize 到 `224 x 224`。
6. BGR 转 RGB。
7. 转 float。
8. 按 ImageNet mean/std 归一化。
9. 调用 `graph.Forward(inputs, true)`。
10. 对输出再做 Softmax。
11. 找最大概率类别。

### 10.2 YOLOv5

YOLOv5 示例在：

```text
mini_infer/test/test_yolov5.cpp
```

流程：

1. 读取 `yolov5s.pnnx.param` 和 `yolov5s.pnnx.bin`。
2. 构建 `RuntimeGraph`。
3. 读取图片。
4. resize 到模型输入尺寸。
5. 转成 Tensor 输入。
6. 调用 `graph.Forward(inputs, true)`。
7. 从输出中解析 bbox、score、class id。
8. 执行 NMS。
9. 在原图上画框并保存输出图片。

## 11. 添加新算子的流程

如果 PNNX 导出的 `.param` 中出现了当前框架不支持的算子，运行时会在 `LayerRegisterer::CreateLayer()` 处找不到对应类型。

新增算子一般需要以下步骤：

### 1. 查看 PNNX 算子类型名

打开 `.pnnx.param`，找到类似这样的类型：

```text
nn.ReLU
torch.flatten
pnnx.Expression
```

这个字符串就是注册时需要使用的 key。

### 2. 新建算子类

在 `mini_infer/source/layer/details` 下新增 `.hpp` 和 `.cpp`，继承 `Layer` 或 `ParamLayer`。

无参数算子一般继承 `Layer`。

有权重或 bias 的算子一般继承 `ParamLayer`。

### 3. 实现 GetInstance

`GetInstance` 负责从 `RuntimeOperator` 里解析参数和权重，然后创建 Layer。

一般函数签名类似：

```cpp
static ParseParameterAttrStatus GetInstance(
    const std::shared_ptr<RuntimeOperator>& op,
    std::shared_ptr<Layer>& layer);
```

### 4. 实现 Forward

真正的计算逻辑写在：

```cpp
InferStatus Forward(
    const std::vector<std::shared_ptr<Tensor<float>>>& inputs,
    std::vector<std::shared_ptr<Tensor<float>>>& outputs) override;
```

### 5. 注册算子

在 `.cpp` 文件底部注册：

```cpp
LayerRegistererWrapper kMyOpGetInstance("pnnx_op_type", MyOpLayer::GetInstance);
```

### 6. 确认 CMake 收集到源码

当前 CMake 使用：

```cmake
aux_source_directory(./source/layer/details DIR_DETAIL_LAYER)
```

所以新增到 `source/layer/details` 下的 `.cpp` 通常会被自动加入构建。

## 12. 当前设计特点

### 优点

- 主流程清楚，适合学习推理框架的基本结构。
- PNNX 到 RuntimeGraph 的转换逻辑直观。
- Layer 注册机制比较灵活，新增算子时不需要修改一堆 if/else。
- Tensor、Operator、Layer 的职责划分比较明确。
- 已经能跑分类和检测两个典型任务。

### 当前限制

- 主要支持 `float32`。
- 不支持动态 batch。
- 节点输出目前假设为单输出。
- Tensor shape 主要支持 2D、3D、4D。
- 算子覆盖还不完整，遇到未注册算子需要手动实现。
- 路径目前多按项目根目录的相对路径书写，运行程序时建议从项目根目录启动。
- 测试和示例目前都打进同一个 `mini_infer` 可执行文件中。

## 13. 如何向别人介绍这个项目

可以这样概括：

> 这是一个 C++ 自制推理框架，使用 PNNX 导出的模型结构和权重作为输入。框架会把 PNNX 图解析成自己的 RuntimeGraph，每个节点对应 RuntimeOperator，再通过 Layer 工厂创建具体算子。推理时按拓扑顺序执行每个 Layer，并通过 RuntimeOperand 在节点之间传递 Tensor。目前实现了卷积、池化、激活、全连接、Softmax、YOLO Detect 等算子，并提供 ResNet18 和 YOLOv5 示例。

更技术一点可以这样说：

> 项目的核心是计算图执行引擎。`RuntimeGraph::Build()` 负责模型加载、节点转换、Layer 创建、Tensor 空间初始化和拓扑排序；`RuntimeGraph::Forward()` 负责按拓扑队列进行数据流转和算子执行。算子层通过静态注册表绑定 PNNX 类型名和 Layer 创建函数，新增算子时只需要实现参数解析、Forward 逻辑和注册语句。

## 14. 推荐继续完善方向

如果后续继续扩展，可以考虑：

1. 拆分框架库和测试可执行文件，让 `mini_infer` 可以作为 library 被其他项目链接。
2. 增加更多单元测试，尤其是每个算子的输入输出对齐测试。
3. 支持更多数据类型，例如 `int8` 或 `float16`。
4. 支持动态 shape 或动态 batch。
5. 把模型路径、图片路径、输入输出节点名改成命令行参数。
6. 增加 benchmark 示例，比较不同算子的耗时。
7. 增加更清晰的错误返回，而不是大量依赖 `CHECK` / `LOG(FATAL)` 终止程序。
8. 将 YOLO 后处理整理成独立模块，方便替换不同检测模型。
