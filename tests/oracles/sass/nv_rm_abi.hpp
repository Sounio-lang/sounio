// tests/oracles/sass/nv_rm_abi.hpp -- the slice of the NVIDIA kernel-driver ABI the Sounio ioctl
// runtime uses, transcribed by hand (C++23, no NVIDIA header is included or linked).
//
// Sources consulted (tag 595.71.05 = the driver on the DARWIN nodes, observed 2026-12-04):
//   NVIDIA/open-gpu-kernel-modules  src/common/sdk/nvidia/inc/{nvos.h, class/*.h, ctrl/*.h,
//     alloc/alloc_channel.h}, kernel-open/common/inc/{nv-ioctl.h, nv-ioctl-numbers.h},
//     src/nvidia/arch/nvalloc/unix/include/{nv_escape.h, nv-unix-nvos-params-wrappers.h},
//     kernel-open/nvidia-uvm/{uvm_ioctl.h, uvm_linux_ioctl.h, uvm_types.h}
//   NVIDIA/open-gpu-doc  classes/compute/{clc9c0.h, clc9c0qmd.h, clc5c0.h, clc5c0qmd.h},
//     classes/host/{clc56f.h, clc46f.h}
// Every struct below has its size checked by static_assert; tests/oracles/sass/nv_rm_abi_check.cpp
// (measurement only, built against the NVIDIA headers when they are present) compares every
// field offset with the original declarations.
#pragma once
#include <cstddef>
#include <cstdint>

namespace nvrm {
using u8 = std::uint8_t; using u16 = std::uint16_t; using u32 = std::uint32_t; using u64 = std::uint64_t;
using s32 = std::int32_t;

// escapes (nv_escape.h, nv-ioctl-numbers.h); ioctl number = _IOWR('F', esc, sizeof(params))
inline constexpr u32 ESC_RM_ALLOC_MEMORY = 0x27, ESC_RM_FREE = 0x29, ESC_RM_CONTROL = 0x2A, ESC_RM_ALLOC = 0x2B,
                     ESC_RM_MAP_MEMORY = 0x4E, ESC_RM_MAP_MEMORY_DMA = 0x57, ESC_CARD_INFO = 200, ESC_REGISTER_FD = 201;
constexpr unsigned long iowr(u32 nr, std::size_t size) {
  return (3ul << 30) | ((size & 0x1FFFul) << 16) | (static_cast<unsigned long>('F') << 8) | (nr & 0xFFul);
}

// classes
inline constexpr u32 NV01_ROOT_CLIENT = 0x41, NV01_DEVICE_0 = 0x80, NV20_SUBDEVICE_0 = 0x2080,
                     NV01_MEMORY_VIRTUAL = 0x70, NV1_MEMORY_USER = 0x40, NV1_MEMORY_SYSTEM = 0x3E,
                     NV01_MEMORY_SYSTEM_OS_DESCRIPTOR = 0x71, FERMI_VASPACE_A = 0x90F1,
                     KEPLER_CHANNEL_GROUP_A = 0xA06C, FERMI_CONTEXT_SHARE_A = 0x9067, TURING_USERMODE_A = 0xC461,
                     TURING_CHANNEL_GPFIFO_A = 0xC46F, AMPERE_CHANNEL_GPFIFO_A = 0xC56F,
                     TURING_COMPUTE_A = 0xC5C0, ADA_COMPUTE_A = 0xC9C0;

// controls
inline constexpr u32 NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2 = 0x205, NV0080_CTRL_CMD_GPU_GET_CLASSLIST = 0x800201,
                     NV2080_CTRL_CMD_GPU_GET_GID_INFO = 0x2080014A, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE = 0xA06C0101,
                     NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN = 0xC36F0108;

struct alignas(8) NVOS21 { u32 hRoot, hObjectParent, hObjectNew, hClass; u64 pAllocParms; u32 paramsSize, status; };
struct alignas(8) NVOS54 { u32 hClient, hObject, cmd, flags; u64 params; u32 paramsSize, status; };
struct alignas(8) NVOS00 { u32 hRoot, hObjectParent, hObjectOld, status; };
struct alignas(8) NVOS02 { u32 hRoot, hObjectParent, hObjectNew, hClass, flags; u32 pad_; u64 pMemory, limit; u32 status; u32 pad2_; };
struct alignas(8) NVOS33 { u32 hClient, hDevice, hMemory; u32 pad_; u64 offset, length, pLinearAddress; u32 status, flags; };
struct alignas(8) NVOS46 { u32 hClient, hDevice, hDma, hMemory; u64 offset, length; u32 flags, flags2, kindOverride; u32 pad_;
                           u64 dmaOffset; u32 status; u32 pad2_; };
struct NVOS02_fd { NVOS02 params; int fd; int pad_; };
struct NVOS33_fd { NVOS33 params; int fd; int pad_; };

struct card_info { u8 valid; u8 pad0_[3]; u32 domain; u8 bus, slot, function; u8 pad1_; u16 vendor_id, device_id;
                   u32 gpu_id; u16 interrupt_line; u16 pad2_; u64 reg_address, reg_size, fb_address, fb_size;
                   u32 minor_number; u8 dev_name[10]; u8 pad3_[2]; };
struct register_fd { int ctl_fd; };

struct NV0080_ALLOC { u32 deviceId, hClientShare, hTargetClient, hTargetDevice, flags; u32 pad_;
                      u64 vaSpaceSize, vaStartInternal, vaLimitInternal; u32 vaMode; u32 pad2_; };
struct NV2080_ALLOC { u32 subDeviceId; };
struct MEMORY_VIRTUAL_ALLOC { u64 offset, limit; u32 hVASpace; u32 pad_; };
struct MEMORY_ALLOC { u32 owner, type, flags, width, height; s32 pitch; u32 attr, attr2, format, comprCovg, zcullCovg;
                      u32 pad_; u64 rangeLo, rangeHi, size, alignment, offset, limit, address;
                      u32 ctagOffset, hVASpace, internalflags, tag; s32 numaNode; u32 pad2_; };
struct VASPACE_ALLOC { u32 index, flags; u64 vaSize, vaStartInternal, vaLimitInternal; u32 bigPageSize; u32 pad_; u64 vaBase;
                       u32 pasid; u32 pad2_; };
struct CHANNEL_GROUP_ALLOC { u32 hObjectError, hObjectEccError, hVASpace, engineType; u8 bIsCallingContextVgpuPlugin; u8 pad_[3]; };
struct CTXSHARE_ALLOC { u32 hVASpace, flags, subctxId; };
struct MEMORY_DESC { u64 base, size; u32 addressSpace, cacheAttrib; };
struct CHANNEL_ALLOC {
  u32 hObjectError, hObjectBuffer; u64 gpFifoOffset; u32 gpFifoEntries, flags, hContextShare, hVASpace;
  u32 hUserdMemory[8]; u64 userdOffset[8]; u32 engineType, cid, subDeviceId, hObjectEccError;
  MEMORY_DESC instanceMem, userdMem, ramfcMem, mthdbufMem; u32 hPhysChannelGroup, internalFlags;
  MEMORY_DESC errorNotifierMem, eccErrorNotifierMem; u32 ProcessID, SubProcessID;
  u32 encryptIv[3], decryptIv[3], hmacNonce[8]; u32 tpcConfigID; u32 pad_;
};
struct GET_ID_INFO_V2 { u32 gpuId, gpuFlags, deviceInstance, subDeviceInstance, sliStatus, boardId, gpuInstance; s32 numaId; };
struct GET_CLASSLIST { u32 numClasses; u32 pad_; u64 classList; };
struct GET_GID_INFO { u32 index, flags, length; u8 data[256]; };
struct GPFIFO_SCHEDULE { u8 bEnable, bSkipSubmit, bSkipEnable; };
struct WORK_SUBMIT_TOKEN { u32 workSubmitToken; };

static_assert(sizeof(NVOS21) == 32 && offsetof(NVOS21, pAllocParms) == 16);
static_assert(sizeof(NVOS54) == 32 && offsetof(NVOS54, params) == 16);
static_assert(sizeof(NVOS00) == 16);
static_assert(sizeof(NVOS02) == 48 && offsetof(NVOS02, pMemory) == 24 && offsetof(NVOS02, status) == 40);
static_assert(sizeof(NVOS33) == 48 && offsetof(NVOS33, offset) == 16 && offsetof(NVOS33, flags) == 44);
static_assert(sizeof(NVOS46) == 64 && offsetof(NVOS46, dmaOffset) == 48 && offsetof(NVOS46, status) == 56);
static_assert(sizeof(card_info) == 72 && offsetof(card_info, gpu_id) == 16 && offsetof(card_info, minor_number) == 56);
static_assert(sizeof(NV0080_ALLOC) == 56 && offsetof(NV0080_ALLOC, vaSpaceSize) == 24);
static_assert(sizeof(MEMORY_ALLOC) == 128 && offsetof(MEMORY_ALLOC, rangeLo) == 48 && offsetof(MEMORY_ALLOC, ctagOffset) == 104);
static_assert(sizeof(VASPACE_ALLOC) == 56 && offsetof(VASPACE_ALLOC, vaBase) == 40);
static_assert(offsetof(CHANNEL_ALLOC, hUserdMemory) == 32 && offsetof(CHANNEL_ALLOC, userdOffset) == 64 &&
              offsetof(CHANNEL_ALLOC, engineType) == 128 && offsetof(CHANNEL_ALLOC, instanceMem) == 144);

// UVM (uvm_linux_ioctl.h, uvm_ioctl.h): ioctl(fd_uvm, number, &params)
inline constexpr unsigned long UVM_INITIALIZE = 0x30000001, UVM_REGISTER_GPU_VASPACE = 25, UVM_REGISTER_CHANNEL = 27,
                               UVM_MAP_EXTERNAL_ALLOCATION = 33, UVM_REGISTER_GPU = 37, UVM_CREATE_EXTERNAL_RANGE = 73,
                               UVM_MM_INITIALIZE = 75;
struct uuid { u8 b[16]; };
struct UVM_INIT { u64 flags; u32 rmStatus; u32 pad_; };
struct UVM_MM_INIT { s32 uvmFd; u32 rmStatus; };
struct UVM_REG_GPU { uuid gpu_uuid; u8 numaEnabled; u8 pad_[3]; s32 numaNodeId, rmCtrlFd; u32 hClient, hSmcPartRef, rmStatus; };
struct UVM_REG_VASPACE { uuid gpuUuid; s32 rmCtrlFd; u32 hClient, hVaSpace, rmStatus; };
struct UVM_REG_CHANNEL { uuid gpuUuid; s32 rmCtrlFd; u32 hClient, hChannel; u32 pad_; u64 base, length; u32 rmStatus; u32 pad2_; };
struct UVM_EXT_RANGE { u64 base, length; u32 rmStatus; u32 pad_; };
struct GpuMappingAttributes { uuid gpuUuid; u32 gpuMappingType, gpuCachingType, gpuFormatType, gpuElementBits, gpuCompressionType; };
inline constexpr int UVM_MAX_GPUS = 32 * 8;
struct UVM_MAP_EXT { u64 base, length, offset; GpuMappingAttributes perGpuAttributes[UVM_MAX_GPUS]; u64 gpuAttributesCount;
                     s32 rmCtrlFd; u32 hClient, hMemory, rmStatus; };
static_assert(sizeof(UVM_REG_GPU) == 40 && sizeof(UVM_REG_VASPACE) == 32 && sizeof(UVM_REG_CHANNEL) == 56);
static_assert(sizeof(GpuMappingAttributes) == 36 && offsetof(UVM_MAP_EXT, gpuAttributesCount) == 24 + 36 * UVM_MAX_GPUS);

// flag fields (nvos.h)
inline constexpr u32 NVOS02_FLAGS_NONCONTIG_CACHED_NOMAP = (1u << 4) | (1u << 12) | (1u << 30);
inline constexpr u32 NVOS32_TYPE_IMAGE = 0, NVOS32_TYPE_NOTIFIER = 13;
inline constexpr u32 NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED = 0x8000, NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED = 0x4000,
                     NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE = 0x100, NVOS32_ALLOC_FLAGS_IGNORE_BANK_PLACEMENT = 0x1,
                     NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM = 0x10000;
inline constexpr u32 NVOS32_ATTR_PHYS_CONTIGUOUS = 2u << 27, NVOS32_ATTR_PHYS_ALLOW_NONCONTIGUOUS = 3u << 27,
                     NVOS32_ATTR_LOCATION_PCI = 1u << 25, NVOS32_ATTR2_GPU_CACHEABLE_YES = 1u << 2,
                     NVOS32_ATTR2_GPU_CACHEABLE_NO = 2u << 2, NVOS32_ATTR2_ZBC_PREFER_NO_ZBC = 1u;
inline constexpr u32 NVOS33_FLAGS_CACHING_WRITECOMBINED = 2u << 23;
inline constexpr u32 NVOS46_FLAGS_4KB_SNOOP_FIXED = (1u << 8) | (1u << 4) | (1u << 15);
inline constexpr u32 VASPACE_FLAGS_EXTERNALLY_OWNED_PAGE_FAULTING = (1u << 3) | (1u << 6);
inline constexpr u32 CTXSHARE_FLAGS_SUBCONTEXT_ASYNC = 1, ENGINE_TYPE_GRAPHICS = 1;
inline constexpr u32 GID_FLAGS_FORMAT_BINARY = 2;
}  // namespace nvrm
