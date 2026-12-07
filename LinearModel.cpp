#include "LinearModel.hpp"

#include <iostream>

LinearModel::LinearModel(float w_in, float b_in): w(w_in), b(b_in){};

void LinearModel::print_vector(const std::vector<float>& vec) const{
    std::cout << "[";
    for(size_t i = 0; i < vec.size(); ++i){
        std::cout << vec[i];
        if(i != vec.size() - 1){
            std::cout << ", ";
        }
    }
    std::cout << "]" << std::endl;
}


float LinearModel::forward(float x) const{
    return w * x + b;
}

float LinearModel::loss(const std::vector<Data>& data_set)const{
    float total_loss = 0.0f;
    for(const Data&data : data_set){
        float prediction = forward(data.x);
        float error = prediction - data.y;
        total_loss += error * error;
    }
    return total_loss/static_cast<float>(data_set.size());
}
    
void LinearModel::train(const std::vector<Data>& data_set, float learning_rate, int epochs){
    float initial_loss = loss(data_set);
    while (epochs--){
        float dw = 0.0f;
        float db = 0.0f;
        for (const Data&data : data_set){
            dw += 2.0f * (forward(data.x) - data.y) * data.x;
            db += 2.0f * (forward(data.x) - data.y);
        }
        w -= learning_rate * dw / static_cast<float>(data_set.size());
        b -= learning_rate * db / static_cast<float>(data_set.size());

        float current_loss = loss(data_set);
        std::cout << "Epoch: " << epochs << ", Loss: " << current_loss << std::endl;
    }
    float final_loss = loss(data_set);
    std::cout << "Training completed." << std::endl;
    std::cout << "Initial Loss: " << initial_loss << std::endl;
    std::cout << "Final Loss: " << final_loss << std::endl;
}

void LinearModel::prediction(const std::vector<float>& x_values) const{
    std::vector<float> predictions;
    predictions.reserve(x_values.size());
    for(float x : x_values){
        predictions.push_back(forward(x));
    }
    std::cout << "The predictions for the given x values are: " << std::endl;
    std::cout << "x values: ";
    print_vector(x_values);
    std::cout << "Predicted y values: ";
    print_vector(predictions);
}