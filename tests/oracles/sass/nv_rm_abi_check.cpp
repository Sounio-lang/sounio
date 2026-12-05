// tests/oracles/sass/nv_rm_abi_check.cpp -- MEASUREMENT ONLY: compares every struct of nv_rm_abi.hpp with the
// NVIDIA declarations (open-gpu-kernel-modules 595.71.05). Build (syntax only is enough):
//   g++ -std=c++20 -fsyntax-only -DNV_UNIX -DNV_LINUX -I$O/src/common/sdk/nvidia/inc -I$O/kernel-open/common/inc \
//       -I$O/src/nvidia/arch/nvalloc/unix/include -I$O/kernel-open/nvidia-uvm nv_rm_abi_check.cpp
// where $O is a checkout of that tag. Not part of any build: the runtime never includes NVIDIA headers.
#include "nv_rm_abi.hpp"
namespace pre { constexpr auto i=nvrm::UVM_INITIALIZE, rg=nvrm::UVM_REGISTER_GPU, me=nvrm::UVM_MAP_EXTERNAL_ALLOCATION, cr=nvrm::UVM_CREATE_EXTERNAL_RANGE, mm=nvrm::UVM_MM_INITIALIZE, rc=nvrm::UVM_REGISTER_CHANNEL, rv=nvrm::UVM_REGISTER_GPU_VASPACE; }
#include <cstddef>
#include <cstdio>
#include "nvtypes.h"
#include "nvos.h"
#include "class/cl0080.h"
#include "class/cl0070.h"
#include "alloc/alloc_channel.h"
#include "ctrl/ctrl0000/ctrl0000gpu.h"
#include "ctrl/ctrl0080/ctrl0080gpu.h"
#include "ctrl/ctrl2080/ctrl2080gpu.h"
#include "ctrl/ctrla06f/ctrla06fgpfifo.h"
#include "nv-ioctl.h"
#include "nv-unix-nvos-params-wrappers.h"
#include "uvm_ioctl.h"
#include "uvm_linux_ioctl.h"

#define EQ(a,b) static_assert(sizeof(a)==sizeof(b), #a " size");
#define OF(a,fa,b,fb) static_assert(offsetof(a,fa)==offsetof(b,fb), #a "." #fa);
EQ(NVOS21_PARAMETERS, nvrm::NVOS21) OF(NVOS21_PARAMETERS,pAllocParms,nvrm::NVOS21,pAllocParms) OF(NVOS21_PARAMETERS,status,nvrm::NVOS21,status)
EQ(NVOS54_PARAMETERS, nvrm::NVOS54) OF(NVOS54_PARAMETERS,params,nvrm::NVOS54,params) OF(NVOS54_PARAMETERS,status,nvrm::NVOS54,status)
EQ(NVOS00_PARAMETERS, nvrm::NVOS00)
EQ(NVOS02_PARAMETERS, nvrm::NVOS02) OF(NVOS02_PARAMETERS,pMemory,nvrm::NVOS02,pMemory) OF(NVOS02_PARAMETERS,limit,nvrm::NVOS02,limit) OF(NVOS02_PARAMETERS,status,nvrm::NVOS02,status)
EQ(NVOS33_PARAMETERS, nvrm::NVOS33) OF(NVOS33_PARAMETERS,offset,nvrm::NVOS33,offset) OF(NVOS33_PARAMETERS,pLinearAddress,nvrm::NVOS33,pLinearAddress) OF(NVOS33_PARAMETERS,flags,nvrm::NVOS33,flags)
EQ(NVOS46_PARAMETERS, nvrm::NVOS46) OF(NVOS46_PARAMETERS,dmaOffset,nvrm::NVOS46,dmaOffset) OF(NVOS46_PARAMETERS,status,nvrm::NVOS46,status) OF(NVOS46_PARAMETERS,flags,nvrm::NVOS46,flags)
EQ(nv_ioctl_nvos02_parameters_with_fd, nvrm::NVOS02_fd) OF(nv_ioctl_nvos02_parameters_with_fd,fd,nvrm::NVOS02_fd,fd)
EQ(nv_ioctl_nvos33_parameters_with_fd, nvrm::NVOS33_fd) OF(nv_ioctl_nvos33_parameters_with_fd,fd,nvrm::NVOS33_fd,fd)
EQ(nv_ioctl_card_info_t, nvrm::card_info) OF(nv_ioctl_card_info_t,gpu_id,nvrm::card_info,gpu_id) OF(nv_ioctl_card_info_t,minor_number,nvrm::card_info,minor_number)
EQ(NV0080_ALLOC_PARAMETERS, nvrm::NV0080_ALLOC) OF(NV0080_ALLOC_PARAMETERS,vaMode,nvrm::NV0080_ALLOC,vaMode)
EQ(NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS, nvrm::MEMORY_VIRTUAL_ALLOC)
EQ(NV_MEMORY_ALLOCATION_PARAMS, nvrm::MEMORY_ALLOC) OF(NV_MEMORY_ALLOCATION_PARAMS,attr2,nvrm::MEMORY_ALLOC,attr2) OF(NV_MEMORY_ALLOCATION_PARAMS,size,nvrm::MEMORY_ALLOC,size) OF(NV_MEMORY_ALLOCATION_PARAMS,numaNode,nvrm::MEMORY_ALLOC,numaNode)
EQ(NV_VASPACE_ALLOCATION_PARAMETERS, nvrm::VASPACE_ALLOC) OF(NV_VASPACE_ALLOCATION_PARAMETERS,vaBase,nvrm::VASPACE_ALLOC,vaBase) OF(NV_VASPACE_ALLOCATION_PARAMETERS,bigPageSize,nvrm::VASPACE_ALLOC,bigPageSize)
EQ(NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS, nvrm::CHANNEL_GROUP_ALLOC)
EQ(NV_CTXSHARE_ALLOCATION_PARAMETERS, nvrm::CTXSHARE_ALLOC)
EQ(NV_CHANNEL_ALLOC_PARAMS, nvrm::CHANNEL_ALLOC) OF(NV_CHANNEL_ALLOC_PARAMS,hContextShare,nvrm::CHANNEL_ALLOC,hContextShare) OF(NV_CHANNEL_ALLOC_PARAMS,userdOffset,nvrm::CHANNEL_ALLOC,userdOffset) OF(NV_CHANNEL_ALLOC_PARAMS,engineType,nvrm::CHANNEL_ALLOC,engineType) OF(NV_CHANNEL_ALLOC_PARAMS,tpcConfigID,nvrm::CHANNEL_ALLOC,tpcConfigID) OF(NV_CHANNEL_ALLOC_PARAMS,ProcessID,nvrm::CHANNEL_ALLOC,ProcessID)
EQ(NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS, nvrm::GET_ID_INFO_V2)
EQ(NV0080_CTRL_GPU_GET_CLASSLIST_PARAMS, nvrm::GET_CLASSLIST)
EQ(NV2080_CTRL_GPU_GET_GID_INFO_PARAMS, nvrm::GET_GID_INFO)
EQ(NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS, nvrm::GPFIFO_SCHEDULE)
EQ(UVM_INITIALIZE_PARAMS, nvrm::UVM_INIT) EQ(UVM_MM_INITIALIZE_PARAMS, nvrm::UVM_MM_INIT)
EQ(UVM_REGISTER_GPU_PARAMS, nvrm::UVM_REG_GPU) OF(UVM_REGISTER_GPU_PARAMS,rmCtrlFd,nvrm::UVM_REG_GPU,rmCtrlFd) OF(UVM_REGISTER_GPU_PARAMS,rmStatus,nvrm::UVM_REG_GPU,rmStatus)
EQ(UVM_REGISTER_GPU_VASPACE_PARAMS, nvrm::UVM_REG_VASPACE)
EQ(UVM_REGISTER_CHANNEL_PARAMS, nvrm::UVM_REG_CHANNEL) OF(UVM_REGISTER_CHANNEL_PARAMS,base,nvrm::UVM_REG_CHANNEL,base)
EQ(UVM_CREATE_EXTERNAL_RANGE_PARAMS, nvrm::UVM_EXT_RANGE)
EQ(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS, nvrm::UVM_MAP_EXT) OF(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS,gpuAttributesCount,nvrm::UVM_MAP_EXT,gpuAttributesCount) OF(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS,rmStatus,nvrm::UVM_MAP_EXT,rmStatus)
static_assert(UVM_INITIALIZE==pre::i && UVM_REGISTER_GPU==pre::rg && UVM_MAP_EXTERNAL_ALLOCATION==pre::me && UVM_CREATE_EXTERNAL_RANGE==pre::cr && UVM_MM_INITIALIZE==pre::mm && UVM_REGISTER_CHANNEL==pre::rc && UVM_REGISTER_GPU_VASPACE==pre::rv);
int main(){ std::puts("ABI OK"); }
