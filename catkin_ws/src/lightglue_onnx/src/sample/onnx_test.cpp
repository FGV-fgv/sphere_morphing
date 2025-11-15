#include <onnxruntime_cxx_api.h>
#include <iostream>

int main() {
    try {
        // OrtApiBase を取得
        const OrtApiBase* api_base = OrtGetApiBase();
        if (!api_base) {
             std::cerr << "Failed to get OrtApiBase." << std::endl;
             return 1;
        }

        // OrtApiBase からバージョン文字列を取得
        const char* version_string = api_base->GetVersionString();
        std::cout << "ONNX Runtime Version: " << version_string << std::endl;

        // 必要であれば、他の操作のために OrtApi も取得できます
        // const OrtApi* ort_api = api_base->GetApi(ORT_API_VERSION);
        // if (!ort_api) {
        //     std::cerr << "Failed to get OrtApi." << std::endl;
        //     return 1;
        // }
        // ... ort_api を使用した処理 ...

    } catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime exception: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}