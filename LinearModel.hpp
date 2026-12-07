#ifndef LINEARMODEL_HPP
#define LINEARMODEL_HPP

#include <vector>
#include "Data.hpp"

class LinearModel {
    private:
        float w{1.0f}; //weight
        float b{1.0f}; //bias
    public:
        LinearModel() = default;

        // Adding Forward Function
        float forward(float x);

        float loss(const std::vector<Data>& data_set)const;

        void train(const std::vector<Data>& data_set, float learning_rate, int epochs);
}


#endif // LINEARMODEL_HPP