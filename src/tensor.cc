#include "../include/mini-llama/tensor.h"

// replace static
namespace {
    void func() {
        return;
    }
}

namespace mini_llama {
    Tensor::Tensor(const std::vector<int>& input_shape, float fill): shape(input_shape){
        int elem_num = 1;
        for(const auto& dim : shape){
            elem_num *= dim;
        }
        data = std::vector<float>(elem_num, fill);
    }
    // index accessors
    float& at(const std::vector<int>& indices) {
        
    }
    Tensor MakeTensor1D(int dim_x, float fill) {
        return Tensor({dim_x}, fill);
    }
    Tensor MakeTensor2D(int dim_x, int dim_y , float fill) {
        return Tensor({dim_x , dim_y} , fill);
    }
    Tensor MakeTensor3D(int dim_x , int dim_y , int dim_z , float fill) {
        return Tensor({dim_x , dim_y , dim_z} , fill);
    }
    Tensor MakeTensor4D(int dim_x , int dim_y , int dim_z , int dim_w, float fill) {
        return Tensor({dim_x , dim_y , dim_z, dim_w} , fill);
    }
}
