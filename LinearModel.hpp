#ifndef LINEARMODEL_HPP
#define LINEARMODEL_HPP

#include <vector>
#include "Data.hpp"

class LinearModel {
    private:
        float w{1.0f}; //weight
        float b{1.0f}; //bias

        // helper function: print a vector of floats
        void print_vector(const std::vector<float>& vec) const;
    public:
        // Constructors
        LinearModel() = default;
        
        LinearModel(float w_in, float b_in);

        // Adding Forward Function
        float forward(float x) const;

        float loss(const std::vector<Data>& data_set)const;

        void train(const std::vector<Data>& data_set, float learning_rate, int epochs);

        void prediction(const std::vector<float>& x_values)const;
};


#endif // LINEARMODEL_HPP