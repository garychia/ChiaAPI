# ChiaAPI

A C++17 cross-platform application framework and numerical computing library. ChiaAPI provides custom containers, mathematical primitives, machine learning algorithms, a desktop windowing system, and an autodiff computation graph — all built from scratch without the C++ STL.

## Libraries

| Library | Type | Namespace | Description |
|---------|------|-----------|-------------|
| **ChiaRuntime** | Static | `ChiaRuntime` | Exception hierarchy (`Exception`, `IndexOutOfBound`, `DividedByZero`, `InvalidArgument`, `NoImplementation`) and CUDA utilities |
| **ChiaData** | Header-only | `ChiaData` | Custom containers (`Array`, `DynamicArray`, `List`, `HashTable`, `Set`, `BST`), strings (`Str`, `String`, `StrStream`, `StringStream`), smart pointers (`Ptr`, `SharedPtr`, `WeakPtr`), type traits, and math primitives (`Vector`, `Matrix`, `Tuple`) |
| **ChiaMath** | Static | `ChiaMath` | Math functions (`Exp`, `NaturalLog`, `Sine`, `Cosine`, `Tangent`, `Power`, `Sigmoid`, `Softmax`, `Gauss`) and random number generation (`IntRange`, `NormalDistribution`, weighted `Choose`) |
| **ChiaAlgs** | Header-only | `ChiaAlgs` | Algorithms including `BinarySearch`, `SearchRange`, and optional CUDA-accelerated kernels |
| **ChiaML** | Static | `ChiaML`, `ChiaML::NN` | Machine learning algorithms (Perceptron, Averaged Perceptron, Gradient Descent), neural network layers (`LinearLayer`, `ReLULayer`, `SoftMaxLayer`, `TanhLayer`, `BatchNormLayer`, `NLLLayer`), and reverse-mode automatic differentiation via `ComputationGraph` |
| **ChiaSystem** | Static | `ChiaSystem` | Desktop application framework (`ChiaApp`, `ChiaWindow`), platform mutex, and DirectX 11 helpers |
| **ChiaTest** | Shared | `ChiaTest` | Lightweight testing framework with `CHECK_IF_TRUE`, `CHECK_IF_EQUAL`, `CHECK_IF_NEAR` macros |

## Dependency Graph

```
ChiaRuntime  (exceptions, utilities)
     |
     v
ChiaData     (containers, strings, math primitives, smart pointers)
     |
     v
ChiaMath     (math functions, random)
     |
     v
ChiaAlgs     (algorithms, CUDA kernels)
     |
     v
ChiaML       (ML algorithms, neural networks, autodiff)
---
ChiaSystem   (windowing, app framework, DirectX)
---
ChiaTest     (testing framework)
```

## Key APIs

### Containers (ChiaData)

```cpp
DynamicArray<int> arr;
arr.Append(10);
arr.Append(20);
arr.RemoveLast();

List<int> list;
list.Append(1);
list.Prepend(0);

HashTable<String, int> map;
map.Insert(u"key", 42);

Set<int> set;
set.Insert(5);

BST<int, String> tree;
tree.Insert(1, u"one");
```

### Math Vectors & Matrices (ChiaData::Math)

```cpp
Vector<double> v1{1.0, 2.0, 3.0};
Vector<double> v2{4.0, 5.0, 6.0};
auto dot = v1.Dot(v2);
auto sum = v1.Add(v2);

Matrix<double> mat = Matrix<double>::Identity(3);
auto transposed = mat.Transpose();
auto product = mat1.Multiply(mat2);
```

### Math Functions (ChiaMath)

```cpp
double y = ChiaMath::Exp(1.0);          // e^1
double s = ChiaMath::Sine(ChiaMath::Constants::Pi / 2);
double p = ChiaMath::Power(2.0, 3.0);   // 8.0
auto sm = ChiaMath::Softmax(myVector);
```

### Neural Networks (ChiaML)

```cpp
DynamicArray<NeuralLayerType> layerTypes = {NeuralLayerType::Linear, NeuralLayerType::BatchNorm, NeuralLayerType::SoftMax};
DynamicArray<Tuple<unsigned int>> shapes{};
shapes.Append(Tuple<unsigned int>{4, 8});
shapes.Append(Tuple<unsigned int>{8, 5});

NeuralNetwork nn(layerTypes, shapes);
nn.Train(trainingData, labels, 500, 0.01f);
auto pred = nn.Predict(input);
```

### Automatic Differentiation (ChiaML)

```cpp
ScalerComputationGraph<double> graph;
auto x = graph.CreateVariable(3.0);
auto y = graph.CreateVariable(4.0);
auto z = x * y + x;  // builds graph
graph.Forward();      // z = 15.0
graph.Backward();     // dz/dx = 5.0, dz/dy = 3.0
```

### Windowing (ChiaSystem)

```cpp
class MyApp : public ChiaApp {
    void Execute() override {
        ChiaWindow window;
        window.Create(*this);
        RegisterWindow(window);
        while (window.IsRunning()) {
            window.Update();
        }
    }
};
```

## Building

Requires CMake 3.22+ and a C++17 compiler. CUDA support is enabled by default.

```bash
mkdir build && cd build
cmake ..
cmake --build .
```

Set `-DCHIA_CUDA_ENABLED=OFF` to disable CUDA.

## Examples

- **ChiaML/NeuralNetwork** — trains a small feedforward network on synthetic data
- **ChiaSystem/EmptyWindow** — creates a blank desktop window
