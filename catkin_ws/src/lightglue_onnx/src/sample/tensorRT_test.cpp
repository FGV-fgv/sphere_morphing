#include <onnxruntime_cxx_api.h>
#include <iostream>
#include <vector>
#include <string>
#include <algorithm> // std::find を使うため

int main() {
    try {
        std::vector<std::string> available_providers = Ort::GetAvailableProviders();
        std::cout << "Available Execution Providers:" << std::endl;
        bool tensorrt_found = false;
        for (const auto& provider : available_providers) {
            std::cout << "- " << provider << std::endl;
            if (provider == "TensorrtExecutionProvider") {
                tensorrt_found = true;
            }
        }

        if (tensorrt_found) {
            std::cout << "\nTensorRT Execution Provider is available." << std::endl;
        } else {
            std::cout << "\nTensorRT Execution Provider is NOT available." << std::endl;
            std::cout << "Please ensure ONNX Runtime was built with TensorRT support." << std::endl;
        }
    } catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime exception: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}