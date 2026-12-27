// Run only under the U250 Slurm allocation and render-node lease.
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

using W = uint64_t;
constexpr unsigned N = 16385;
constexpr W guard = 0xbad0cafef00dcafeULL;
using Frame = std::vector<W>;

static void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

static W state(unsigned frame, unsigned i) {
    if (!frame) return (W(i & 511) << 55) | 5;
    if (i < 4) return i == 0 ? 0 : i == 1 ? ~W(0) : (W(1)<<63) - (i-2);
    return (i + frame) * 0x9e3779b97f4a7c15ULL ^ (i >> 3);
}

int main(int argc, char** argv) try {
    require(argc == 3, "expected BDF and UUID");
    xrt::device device{std::string(argv[1])};
    xrt::xclbin image{std::string("recover_frame.hw.xclbin")};
    require(image.get_uuid().to_string() == argv[2], "unexpected image");
    auto uuid = device.load_xclbin(image);
    require(uuid.to_string() == argv[2], "load mismatch");
    xrt::hw_context context(device, uuid, xrt::hw_context::access_mode::exclusive);
    xrt::kernel kernel(context, "recover_frame:{recover_frame_1}");
    constexpr size_t bytes = sizeof(W)*N;
    constexpr size_t capacity = sizeof(W)*(N+2);
    xrt::bo original(device, bytes, kernel.group_id(0));
    xrt::bo encoded(device, bytes, kernel.group_id(0));
    xrt::bo output(device, capacity, kernel.group_id(1));
    require(original.address() != encoded.address(), "aliased inputs");
    std::ofstream log("board.bin", std::ios::binary);
    Frame src(N), result(N+2);
    unsigned calls = 0;
    auto upload = [&](xrt::bo& bo) {
        bo.write(src.data(), bytes, 0);
        bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    };
    auto command = [&](xrt::bo& in, unsigned op, W x, W status) {
        std::fill(result.begin(), result.end(), guard);
        output.write(result.data(), capacity, 0);
        output.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        auto run = kernel(in, output, op, x);
        require(run.wait() == ERT_CMD_STATE_COMPLETED, "command failed");
        output.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        output.read(result.data(), capacity, 0);
        require(result[N] == status && result[N+1] == guard, "status or guard");
        if (status) require(std::all_of(result.begin(), result.begin()+N,
                                       [](W a){return a == guard;}), "invalid command wrote data");
        log.write(reinterpret_cast<const char*>(result.data()), capacity);
        require(log.good(), "trace write failed");
        ++calls;
    };
    upload(original);
    command(original, 1, 0, 1);
    for (unsigned f=0; f<3; ++f) {
        W x = f == 0 ? 17 : f == 1 ? ~W(0) : (W(1)<<63);
        for (unsigned i=0; i<N; ++i) src[i] = state(f,i);
        upload(original);
        command(original, 0, x, 0);
        for (unsigned i=0; i<N; ++i)
            require(result[i] == 512*(3*src[i]+x)+7, "forward mismatch");
        std::fill(src.begin(), src.end(), 0);
        upload(original);
        original.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        original.read(src.data(), bytes, 0);
        require(std::all_of(src.begin(), src.end(), [](W a){return !a;}), "overwrite failed");
        std::copy_n(result.begin(), N, src.begin());
        if (f == 2) src[12] += 1536;
        upload(encoded);
        if (!f) {
            command(original, 0, 0, 1);
            command(original, 9, 0, 1);
        }
        command(encoded, 1, x, 0);
        for (unsigned i=0; i<N; ++i)
            require(result[i] == state(f,i)+(f==2 && i==12), "inverse mismatch");
    }
    command(original, 1, 0, 1);
    log.close();
    require(log.good() && calls == 10, "incomplete trace");
    require(device.get_xclbin_uuid().to_string() == argv[2], "image changed");
    std::cout << "HR120_PHYSICAL_PASS frames=3 commands=10 overwrite_readbacks=3 uuid="
              << argv[2] << std::endl;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
