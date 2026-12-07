# Two-Variable Linear Regression

This C++ project fits a linear model to samples with one input value `x` and one target value `y`. It learns the weight and bias for the equation:

```text
prediction = weight * x + bias
```

Training uses batch gradient descent to reduce the mean squared error over the provided dataset. After training, the program prints predictions for a set of input values.

## Requirements

- GNU Make
- A C++ compiler with C++17 support (the provided makefile uses `g++`)

## Build and run

The makefile in this repository is named `MakeFile`, so pass its name explicitly:

```sh
make -f MakeFile all
make -f MakeFile run
```

To remove the generated executable and object/dependency files:

```sh
make -f MakeFile clean
```

The example dataset, prediction inputs, learning rate, and number of training epochs are currently set in `main.cpp`. Edit those values to run the model on different data.

## Data and model functions

`Data.hpp` defines a `Data` struct with two `float` fields: `x` (the input) and `y` (the target).

`LinearModel` in `LinearModel.hpp` and `LinearModel.cpp` provides:

- `LinearModel()` initializes the weight and bias to `1.0`.
- `LinearModel(float w_in, float b_in)` initializes the model with the supplied weight and bias.
- `forward(float x)` computes the model's prediction for one input.
- `loss(const std::vector<Data>& data_set)` computes the mean squared error over a dataset.
- `train(const std::vector<Data>& data_set, float learning_rate, int epochs)` updates the weight and bias using gradient descent and reports training loss.
- `prediction(const std::vector<float>& x_values)` computes and prints predictions for the supplied inputs.

The private `print_vector` helper formats vectors for the prediction output.
