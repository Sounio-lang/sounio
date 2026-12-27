// Link with hr120_frame_witness.cpp instead of the generated CPU kernel.
// The Slurm launcher holds the render-node lock throughout the test.
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>

using Word = unsigned long long;
constexpr size_t input_bytes = 16385 * sizeof(Word);
constexpr size_t output_bytes = input_bytes + 2 * sizeof(Word);

static std::string required(const char* name) {
    auto value = std::getenv(name);
    if (!value || !*value) throw std::runtime_error(name);
    return value;
}

struct Board {
    xrt::device device{required("HR_BDF")};
    std::string expected = required("HR_UUID");
    xrt::uuid load() {
        xrt::xclbin image{std::string("recover_frame.hw.xclbin")};
        if (image.get_uuid().to_string() != expected) throw std::runtime_error("wrong image");
        auto id = device.register_xclbin(image);
        if (id.to_string() != expected) throw std::runtime_error("load failed");
        return id;
    }
    xrt::hw_context context{device, load(), xrt::hw_context::access_mode::exclusive};
    xrt::kernel kernel{context, "recover_frame:{recover_frame_1}"};
    xrt::bo input{device, input_bytes, static_cast<unsigned>(kernel.group_id(0))};
    xrt::bo output{device, output_bytes, static_cast<unsigned>(kernel.group_id(1))};
    std::ofstream trace{"witness.bin", std::ios::binary};
};

extern "C" void recover_frame(const Word* src, Word* dst, unsigned op, Word x) {
    static Board b;
    b.input.write(src, input_bytes, 0);
    b.input.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    b.output.write(dst, output_bytes, 0);
    b.output.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    auto run = b.kernel(b.input, b.output, op, x);
    if (run.wait() != ERT_CMD_STATE_COMPLETED || b.device.get_xclbin_uuid().to_string() != b.expected)
        throw std::runtime_error("XRT execution failed");
    b.output.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    b.output.read(dst, output_bytes, 0);
    b.trace.write(reinterpret_cast<const char*>(dst), output_bytes).flush();
    if (!b.trace) throw std::runtime_error("trace failed");
}
