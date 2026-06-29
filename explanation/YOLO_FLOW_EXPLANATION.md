# 用 YOLOv5 理解 mini_infer 的完整流程

这份文档只用 YOLOv5 这一条线来解释 `mini_infer`。目的不是一开始就陷进某个函数细节，而是先建立整体系统认识：我们到底在做什么，为什么要这样做，每一步在整个推理框架里承担什么角色。

可以先把项目理解成一句话：

> 我们要用 C++ 自己实现一个能跑 YOLOv5 的推理流程，而不是调用 ncnn、TensorRT、ONNX Runtime 这些现成推理引擎。

这里的重点不是“检测一张图片”，而是“自己实现图片从输入到检测结果之间的那套推理系统”。

## 1. 我们最终想完成什么

YOLOv5 的目标很直接：

```text
输入一张图片
    -> 找出图片里有哪些目标
    -> 给出每个目标的位置、类别和置信度
    -> 把框画回原图
```

在示例里，输入是：

```text
mini_infer/model_file/car.jpg
```

输出是：

```text
output0.jpg
```

但从框架角度看，中间其实发生了很多事：

```text
图片
    -> 预处理成 Tensor
    -> 加载 YOLOv5 模型结构和权重
    -> 构建计算图
    -> 按顺序执行卷积、激活、拼接、上采样、Detect 等算子
    -> 得到模型输出 Tensor
    -> 解析候选框
    -> NMS 去重
    -> 坐标映射回原图
    -> 画框保存
```

`mini_infer` 最核心的工作在中间这一段：

```text
加载模型结构和权重
    -> 构建计算图
    -> 执行算子
    -> 得到输出 Tensor
```

图片预处理和画框后处理是为了让 YOLO 示例完整跑起来；真正体现“推理框架”的，是计算图和算子执行系统。

## 2. 为什么不能直接拿 PyTorch 模型来跑

YOLOv5 原本一般是 PyTorch 模型，例如 `.pt` 文件。PyTorch 模型里包含很多 Python 侧的信息，C++ 推理框架不能直接简单读取并执行。

所以我们需要一个中间格式。

这个项目选择 PNNX，流程是：

```text
PyTorch YOLOv5
    -> TorchScript .pt
    -> PNNX 导出
    -> yolov5s.pnnx.param + yolov5s.pnnx.bin
```

这两个文件分别承担不同角色：

- `.pnnx.param`：告诉我们模型有哪些节点、每个节点是什么算子、节点之间怎么连接、输入输出 shape 是什么。
- `.pnnx.bin`：保存卷积核、bias、Detect 需要的 anchor、stride 等权重数据。

所以 PNNX 的意义不是替我们推理，而是把 PyTorch 模型变成 C++ 更容易解析的模型描述。

我们真正想练的是后面这件事：

```text
拿到模型描述以后，自己写代码把它跑起来。
```

## 3. YOLO 模型在 param 文件里长什么样

打开：

```text
mini_infer/model_file/yolov5s.pnnx.param
```

你会看到一行一行的算子描述。简化以后，大概像这样：

```text
pnnx.Input
nn.Conv2d
nn.SiLU
...
torch.cat
nn.Upsample
...
models.yolo.Detect
pnnx.Output
```

这说明 YOLOv5 在 PNNX 看来就是一张计算图：

```text
输入节点
    -> 很多卷积、激活、拼接、上采样
    -> Detect 检测头
    -> 输出节点
```

我们要做的第一件事，就是把这些文本里的节点变成 C++ 里的对象。

也就是：

```text
.pnnx.param 中的一行算子
    -> RuntimeOperator
```

例如：

```text
nn.Conv2d model.0.conv ...
```

会变成一个内部节点：

```text
RuntimeOperator
    name = model.0.conv
    type = nn.Conv2d
    params = stride / padding / kernel_size / groups ...
    attribute = weight / bias ...
```

这样，模型就不再只是文件，而是变成了程序内存中的图结构。

## 4. 为什么要构建计算图

神经网络不是简单的一串函数调用，尤其是 YOLOv5 这种模型，中间有分支、拼接、上采样和多尺度检测。

比如 YOLOv5 会有类似这样的结构：

```text
浅层特征
      \
       -> concat -> 后续卷积
      /
深层特征上采样
```

也就是说，一个节点的输出可能会给后面的某个节点当输入；某个节点也可能需要多个前面节点的输出。

所以我们不能只写：

```cpp
conv1();
conv2();
conv3();
```

而是要先知道：

```text
谁依赖谁？
谁的输出要传给谁？
哪个节点应该先执行？
哪个节点必须等多个输入都准备好？
```

这就是计算图要解决的问题。

在代码里，整张图由 `RuntimeGraph` 管理，每个节点是 `RuntimeOperator`：

```text
RuntimeGraph
    -> RuntimeOperator 1
    -> RuntimeOperator 2
    -> RuntimeOperator 3
    -> ...
```

每个 `RuntimeOperator` 会保存：

- 自己叫什么。
- 自己是什么类型的算子。
- 自己有哪些输入。
- 自己有哪些输出。
- 自己后面连接了哪些节点。
- 自己对应哪个真正执行计算的 `Layer`。

## 5. 为什么要有 Layer

`RuntimeOperator` 更像是“图里的节点信息”，它知道自己是 `nn.Conv2d`，也知道参数和权重在哪里。

但真正执行卷积计算的，不应该是 `RuntimeOperator` 本身，而是具体的算子实现。

所以项目里有 `Layer`：

```text
RuntimeOperator
    -> 保存节点信息

Layer
    -> 真正执行计算
```

例如：

```text
type = nn.Conv2d
    -> ConvolutionLayer

type = nn.SiLU
    -> SiLULayer

type = torch.cat
    -> CatLayer

type = models.yolo.Detect
    -> YoloDetectLayer
```

这样做的好处是职责清楚：

- 图系统只关心节点怎么连接、怎么调度。
- 算子系统只关心输入 Tensor 怎么算成输出 Tensor。

如果以后要新增一个算子，只需要新增一个 Layer 并注册它，不需要重写整张图的执行逻辑。

## 6. 为什么要有算子注册

PNNX 文件里写的是字符串：

```text
nn.Conv2d
nn.SiLU
models.yolo.Detect
```

C++ 里真正执行的是类：

```text
ConvolutionLayer
SiLULayer
YoloDetectLayer
```

中间需要一个映射关系：

```text
"nn.Conv2d"             -> ConvolutionLayer::GetInstance
"nn.SiLU"               -> SiLULayer::GetInstance
"models.yolo.Detect"    -> YoloDetectLayer::GetInstance
```

这就是 `LayerRegisterer` 做的事情。

它相当于一个全局表：

```text
PNNX 算子类型名 -> 创建 Layer 的函数
```

构建图的时候，框架看到一个节点类型是 `nn.Conv2d`，就去注册表里找对应的创建函数，然后创建出 `ConvolutionLayer`。

如果注册表里找不到，就说明这个 PNNX 算子当前框架还没实现。

这也是为什么新增算子时要做三件事：

```text
实现 Layer
解析参数和权重
注册 PNNX 类型名
```

## 7. 为什么要拓扑排序

计算图有依赖关系。一个节点必须等它的输入准备好以后才能执行。

例如：

```text
A -> B -> C
```

那肯定要先跑 A，再跑 B，再跑 C。

但 YOLOv5 里有分支：

```text
A -> B ----\
            -> D
A -> C ----/
```

这里 D 必须等 B 和 C 都执行完，因为 D 需要两个输入。

所以框架需要先根据图的连接关系排出一个合法的执行顺序，这个过程就是拓扑排序。

在 `mini_infer` 中，`RuntimeGraph::Build()` 会构建 `topo_operators_`。后面 `Forward()` 就按照这个顺序执行。

你可以把它理解成：

```text
Build 阶段：
    先安排好“推理时每一步该跑谁”

Forward 阶段：
    按安排好的顺序逐个执行
```

这样 Forward 就不需要临时思考复杂依赖了。

## 8. 一张图片进入 YOLO 示例以后发生了什么

代码入口在：

```text
mini_infer/test/test_yolov5.cpp
```

测试用例调用：

```cpp
YoloDemo(image_paths, param_path, bin_path, batch_size);
```

现在按流程看。

### 8.1 创建 RuntimeGraph

```cpp
RuntimeGraph graph(param_path, bin_path);
```

这一步只是告诉框架：

```text
模型结构在 yolov5s.pnnx.param
模型权重在 yolov5s.pnnx.bin
```

它还没有真正执行模型。

### 8.2 Build 模型图

```cpp
graph.Build("pnnx_input_0", "pnnx_output_0");
```

这一步是框架准备工作的核心。

它会做：

```text
读取 PNNX 模型
    -> 创建 RuntimeOperator
    -> 解析参数和权重
    -> 建立节点连接关系
    -> 创建每个节点对应的 Layer
    -> 初始化中间 Tensor 空间
    -> 拓扑排序
```

也就是说，`Build()` 之后，模型已经从文件变成一张可以执行的 C++ 计算图。

### 8.3 图片预处理

```cpp
sftensor input = PreProcessImage(input_image, input_h, input_w);
```

YOLOv5 需要固定输入大小，这里是：

```text
1 x 3 x 640 x 640
```

预处理做了几件事：

```text
原图
    -> Letterbox 到 640x640
    -> BGR 转 RGB
    -> 归一化到 0~1
    -> HWC 转成 CHW
    -> 填入 Tensor<float>
```

为什么要这么做？

因为 OpenCV 读出来的图片通常是：

```text
H x W x C，BGR，uint8，0~255
```

而模型需要的是：

```text
C x H x W，RGB，float，0~1
```

所以预处理是在把“图片格式”转换成“模型输入 Tensor 格式”。

### 8.4 Forward 推理

```cpp
outputs = graph.Forward(inputs, true);
```

这一步才是真正跑模型。

Forward 会按照 Build 时排好的拓扑顺序遍历所有节点：

```text
pnnx.Input
    -> nn.Conv2d
    -> nn.SiLU
    -> ...
    -> torch.cat
    -> nn.Upsample
    -> ...
    -> models.yolo.Detect
    -> pnnx.Output
```

对于每个普通算子：

```text
取输入 Tensor
    -> 调用对应 Layer 的 Forward
    -> 写入输出 Tensor
    -> 把输出传给后继节点
```

最后返回的是 YOLO Detect 之后的输出 Tensor。

### 8.5 YOLO Detect 输出是什么

YOLOv5 的 Detect 层会把三个尺度的检测结果合并。

在这个模型中，输出形状可以理解成：

```text
1 x 25200 x 85
```

其中：

- `1`：batch size。
- `25200`：所有候选框数量。
- `85`：每个候选框的信息。

每个候选框的 85 个值大致是：

```text
x, y, w, h, object_conf, class0, class1, ..., class79
```

也就是：

```text
4 个框坐标
1 个目标置信度
80 个类别分数
```

这时模型只是给出了大量候选框，还没有最终决定哪些框要保留。

### 8.6 后处理

后处理代码也在 `test_yolov5.cpp`。

它主要做：

```text
遍历 25200 个候选框
    -> 过滤 object_conf 太低的框
    -> 找每个框概率最高的类别
    -> 计算最终置信度
    -> NMS 去掉重复框
    -> 把 640x640 坐标映射回原图
    -> 画框保存
```

其中 NMS 的意义是：同一个目标可能会被多个候选框框住，我们只保留最好的那个。

## 9. Build 和 Forward 的区别

这是理解项目时很重要的一点。

### Build 是准备模型

`Build()` 做的是：

```text
模型文件 -> 可执行计算图
```

它处理的是结构问题：

- 模型有哪些节点？
- 节点之间怎么连接？
- 每个节点是什么算子？
- 每个算子参数和权重是什么？
- 执行顺序是什么？
- 中间 Tensor 空间怎么准备？

### Forward 是执行模型

`Forward()` 做的是：

```text
输入 Tensor -> 输出 Tensor
```

它处理的是数据问题：

- 输入图片 Tensor 进入图。
- 每个 Layer 做自己的计算。
- 节点之间传递中间结果。
- 最终拿到输出 Tensor。

所以可以理解为：

```text
Build 只需要对一个模型做一次。
Forward 可以对很多张图片反复做。
```

## 10. 从系统流程慢慢聚焦到代码

现在有了整体认识以后，再看代码会清楚很多。

### 第一层：示例入口

先看：

```text
mini_infer/test/test_yolov5.cpp
```

重点看三个函数：

- `TEST(test_network, yolov5)`：准备模型路径和图片路径。
- `YoloDemo()`：串起建图、预处理、推理和后处理。
- `PreProcessImage()`：把图片变成模型输入 Tensor。

这层回答的是：

```text
一张图片怎么进入项目，最后怎么变成 output0.jpg？
```

### 第二层：计算图系统

再看：

```text
mini_infer/include/runtime/runtime_ir.hpp
mini_infer/source/runtime_ir.cpp
```

重点看：

- `RuntimeGraph::Init()`
- `RuntimeGraph::Build()`
- `RuntimeGraph::Forward()`
- `RuntimeGraph::ProbeNextLayer()`

这层回答的是：

```text
模型文件怎么变成计算图？
计算图怎么执行？
节点之间的数据怎么传？
```

### 第三层：节点和数据

再看：

```text
mini_infer/include/runtime/runtime_op.hpp
mini_infer/source/runtime_op.cpp
mini_infer/include/data/tensor.hpp
mini_infer/source/tensor.cpp
```

重点理解：

- `RuntimeOperator` 表示图里的一个节点。
- `RuntimeOperand` 表示节点之间传递的数据。
- `Tensor<float>` 保存真正的数值。
- `InitOperatorInput()` / `InitOperatorOutput()` 根据 shape 准备 Tensor 空间。

这层回答的是：

```text
图里面的节点、边、数据分别是什么？
```

### 第四层：算子系统

最后看：

```text
mini_infer/include/layer/abstract/layer.hpp
mini_infer/source/layer/abstract/layer.cpp
mini_infer/include/layer/abstract/layer_factory.hpp
mini_infer/source/layer/abstract/layer_factory.cpp
mini_infer/source/layer/details
```

重点理解：

- `Layer` 是算子基类。
- `Layer::Forward()` 会从当前节点里取输入输出 Tensor。
- `LayerRegisterer` 负责从 PNNX 类型创建具体 Layer。
- `details` 目录下是每个具体算子的计算逻辑。

这层回答的是：

```text
每个算子到底怎么执行？
PNNX 里的 nn.Conv2d 怎么对应到 C++ 的 ConvolutionLayer？
```

## 11. 用一条总流程串起来

最终可以把整个 YOLO 推理理解成下面这条链：

```text
1. 训练好的 YOLOv5 模型
       |
       v
2. 通过 PNNX 导出 yolov5s.pnnx.param / yolov5s.pnnx.bin
       |
       v
3. RuntimeGraph 读取 param/bin
       |
       v
4. 每个 PNNX 算子变成 RuntimeOperator
       |
       v
5. LayerRegisterer 根据算子类型创建具体 Layer
       |
       v
6. RuntimeGraph 建立节点连接并拓扑排序
       |
       v
7. OpenCV 读取图片并预处理成 Tensor
       |
       v
8. RuntimeGraph::Forward 按拓扑顺序执行所有 Layer
       |
       v
9. YoloDetectLayer 合并三个尺度的检测输出
       |
       v
10. 后处理过滤框、NMS、坐标还原
       |
       v
11. 在原图上画框并保存 output0.jpg
```

你在这个项目里做的核心事情是第 3 到第 9 步。

也就是：

```text
自己实现一个能读取模型、构建图、执行算子、产出 YOLO 输出的 C++ 推理框架。
```

第 1 到第 2 步是模型准备。

第 10 到第 11 步是 YOLO 应用层后处理。

## 12. 这个项目的价值在哪里

如果只是想检测图片，直接用 PyTorch、ncnn、ONNX Runtime 都可以。

但这个项目的价值是：你把推理框架的核心机制自己实现了一遍。

你实际理解和实现的是：

- 模型文件如何描述一张计算图。
- C++ 如何把模型文件解析成运行时结构。
- 算子节点如何保存参数、权重、输入和输出。
- 为什么需要 Layer 抽象和注册机制。
- 为什么计算图需要拓扑排序。
- Tensor 如何在节点之间流动。
- YOLO Detect 这种特殊检测头如何接入统一的图执行系统。

所以它不是一个单纯的 YOLO Demo。

更准确地说：

> 这是一个以 YOLOv5 为示例验证的自制 C++ 推理框架。YOLOv5 只是用来证明框架真的能完成复杂模型的端到端推理。

## 13. 读代码时不要一开始纠结什么

第一次读的时候，可以先暂时不要纠结：

- 每个卷积循环怎么写。
- Armadillo 的矩阵细节。
- YOLO anchor grid 的每个公式。
- 每个状态码代表什么。
- 每个 `.param` 字段的完整语法。

先抓主线：

```text
模型怎么进来？
图怎么建起来？
算子怎么被创建？
输入怎么流过图？
输出怎么变成检测框？
```

这条线通了以后，再回头看每个算子的数学实现，会轻松很多。

