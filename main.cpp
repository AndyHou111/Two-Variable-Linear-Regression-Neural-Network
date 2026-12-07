#include "Data.hpp"
#include "LinearModel.hpp"

int main(){
    std::vector<Data> data_set = {
        {1.0f, 2.0f},
        {2.0f, 3.7f},
        {3.0f, 5.8f},
        {4.0f, 8.2f},
        {5.0f, 10.3f},
        {6.0f, 12.1f},
        {7.0f, 13.9f}
    };

    std::vector<float> x_values = {
        10.0f, 15.0f, 20.0f, 25.0f, 30.0f
    };

    LinearModel model;
    float learning_rate = 0.01f;
    int epochs = 100;
    model.train(data_set, learning_rate, epochs);
    model.prediction(x_values);
}