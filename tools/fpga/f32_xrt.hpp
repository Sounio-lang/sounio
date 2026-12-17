#pragma once
#include "f32_session.hpp"
#include <thread>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>

namespace sounio::f32 {
// A preloaded image, pinned by its UUID. Do not reprogram a shared card.
// Explicit CU binding prevents XRT from dispatching to another replica.
class XrtQueue {
    xrt::device device;
    xrt::uuid image;
    xrt::hw_context context;
    xrt::kernel kernel;
    xrt::bo output;
    std::optional<xrt::run> pending;

    void check_image() const {
        if (device.get_xclbin_uuid().to_string() != image.to_string())
            throw std::runtime_error("image changed: close session");
    }

    xrt::hw_context open_exclusive() const {
        check_image();
        return xrt::hw_context(device, image, xrt::hw_context::access_mode::exclusive);
    }

public:
    XrtQueue(const std::string &bdf, const xrt::uuid &expected)
        : XrtQueue(xrt::device(bdf), expected) {}

    // XRT 2.23 looks up registered image metadata on the specific open
    // device. Reuse that handle when the caller registered a preloaded CU.
    XrtQueue(const xrt::device &registered_device, const xrt::uuid &expected)
        : device(registered_device), image(expected),
          context(open_exclusive()),
          kernel(context, "hr9:{hr9_1}"),
          output(device, sizeof(Snapshot), kernel.group_id(1)) {
        check_image();
    }

    void fence(Millis timeout) {
        check_image();
        // XRT documents that unrelated completions can mask wait(timeout).
        // Poll this run only. Keep it alive on timeout for a later fence.
        const auto start = std::chrono::steady_clock::now();
        while (pending) {
            if (std::chrono::steady_clock::now() - start >= timeout) throw Timeout();
            switch (pending->state()) {
            case ERT_CMD_STATE_COMPLETED:
                pending.reset();
                break;
            case ERT_CMD_STATE_NEW:
            case ERT_CMD_STATE_QUEUED:
            case ERT_CMD_STATE_SUBMITTED:
            case ERT_CMD_STATE_RUNNING:
                std::this_thread::yield();
                break;
            case ERT_CMD_STATE_TIMEOUT:
                throw Timeout();
            default:
                throw std::runtime_error("run failed: close session");
            }
        }
        check_image();
    }

    Snapshot exchange(int64_t cmd, Snapshot words, Millis timeout) {
        check_image();
        if (pending) throw std::logic_error("unfenced run");
        output.write(words.data(), sizeof(words), 0);
        output.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        xrt::run run(kernel);
        run.set_arg(0, cmd);
        run.set_arg(1, output);
        pending.emplace(std::move(run));
        pending->start();
        fence(timeout);
        output.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        output.read(words.data(), sizeof(words), 0);
        check_image();
        return words;
    }

    ~XrtQueue() {
        if (pending) {
            try { pending->abort(); } catch (...) {
                // Keep the CU leased until the old run has stopped.
                pending->wait();
            }
        }
    }
};

using XrtSession = Session<XrtQueue>;
} // namespace sounio::f32
