#ifndef INCLUDE_MINI_LLAMA_TENSOR_H
#define INCLUDE_MINI_LLAMA_TENSOR_H

#include <cstddef>
#include <vector> 

namespace mini_llama {
    // tensor for f32
    struct Tensor {
        std::vector<float> data;
        std::vector<int> shape;

        Tensor() = default;
        explicit Tensor(const std::vector<int>& input_shape, float fill = 0.0f);

        // total number of elements
        std::size_t size() const {
            return data.size();
        } 
        std::size_t totalElemNum() const {
            return data.size();
        }

        // index accessors
        float& at(const std::vector<int>& indices);
        float& at2(int dim_x , int dim_y);
        float& at3(int dim_x , int dim_y , int dim_z);
        float& at3(int dim_x , int dim_y , int dim_z, int dim_w);

        float at(const std::vector<int>& indices) const;
        float at2(int dim_x , int dim_y) const;
        float at3(int dim_x , int dim_y , int dim_z) const;
        float at3(int dim_x , int dim_y , int dim_z, int dim_w) const;
    };
    Tensor& MakeTensor1D(int dim_x, float fill = 0.0f) {
            return Tensor({dim_x}, fill);
    }
    Tensor& MakeTensor2D(int dim_x, int dim_y , float fill = 0.0f){
        return Tensor({dim_x , dim_y} , fill);
    }
    Tensor& MakeTensor3D(int dim_x , int dim_y , int dim_z , float 0.0f){
        return Tensor({dim_x , dim_y , dim_z} , fill);
    }
    Tensor& MakeTensor4D(int dim_x , int dim_y , int dim_z , int dim_w, float 0.0f){
        return Tensor({dim_x , dim_y , dim_z, dim_w} , fill);
    }
}
#endif