// XRT-only runner. Validation is against the complete original Sounio tuples.
#include <algorithm>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Word = int64_t;
using Frame = std::vector<Word>;
constexpr unsigned limit = 2048;
constexpr Word poison = 0x5abef00ddeadca11;
void require(bool condition, const std::string& reason) {
    if (!condition) throw std::runtime_error(reason);
}

int main(int argc, char** argv) try {
    require(argc==3, "expected BDF and xclbin UUID");
    xrt::device device{std::string(argv[1])};
    xrt::xclbin image{std::string("resident.hw.xclbin")};
    require(image.get_uuid().to_string()==argv[2], "image UUID");
    auto uuid=device.register_xclbin(image);
    require(uuid.to_string()==argv[2],"registered UUID");
    xrt::hw_context ctx(device,uuid,xrt::hw_context::access_mode::exclusive);
    std::ofstream trace("board.bin",std::ios::binary);
    trace.exceptions(std::ios::failbit | std::ios::badbit);
    for (unsigned dim : {16u,32u}) {
        const unsigned width=dim+(dim==16 ? 6 : 2), stride=width+2*dim;
        std::ifstream file("v"+std::to_string(dim)+".txt");
        Frame ref;
        Word value;
        while (file >> value) ref.push_back(value);
        require(file.eof() && ref.size()==2*limit*stride,"native vectors");
        for (unsigned inv=0;inv<2;++inv) {
            const std::string top="hr"+std::to_string(dim)+(inv ? "_inv" : "_fwd");
            xrt::kernel k(ctx,top+":{"+top+"_1}");
            Frame src(width*limit), dst(dim*limit+2);
            xrt::bo in(device,src.size()*8,static_cast<unsigned>(k.group_id(0)));
            xrt::bo out(device,dst.size()*8,static_cast<unsigned>(k.group_id(1)));
            require(in.address()!=out.address(),"buffer alias");
            for (unsigned round=0;round<8;++round) {
                const unsigned n=round==0 ? 1 : round==1 ? 67 : round==2 ? 1024 :
                                 round==6 ? 0 : round==7 ? limit+1 : limit;
                const unsigned gap=round==1 ? 31 : n;
                const bool legal=n>0 && n<=limit;
                std::fill(dst.begin(),dst.end(),poison);
                std::fill(src.begin(),src.end(),poison);
                if (legal) for (unsigned i=0;i<n;++i) {
                    const auto r=&ref[(round==4 ? limit+i : i)*stride];
                    for(unsigned j=0;j<dim;++j) {
                        require(r[j]==r[width+dim+j],"native inverse");
                        src[j*n+i]=r[(inv?width:0)+j];
                    }
                    for(unsigned j=dim;j<width;++j) src[j*n+i]=r[j];
                }
                in.write(src.data());
                in.sync(XCL_BO_SYNC_BO_TO_DEVICE);
                out.write(dst.data());
                out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
                auto start=std::chrono::steady_clock::now();
                auto run=k(in,out,n,gap);
                require(run.wait()==ERT_CMD_STATE_COMPLETED,top+" command");
                auto host_us=std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now()-start).count();
                require(device.get_xclbin_uuid()==uuid,"device changed");
                out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
                out.read(dst.data());
                const unsigned used=legal ? n*dim+1 : 0;
                for (size_t i=used;i<dst.size();++i) require(dst[i]==poison,top+" tail overwritten");
                if (!legal) {
                    std::cout<<top<<" refused rows="<<n<<std::endl;
                    continue;
                }
                for (unsigned i=0;i<n;++i) for(unsigned j=0;j<dim;++j) {
                    auto expected=ref[(round==4 ? limit+i : i)*stride+(inv?width+dim:width)+j];
                    require(dst[j*n+i]==expected,top+" wrong word "+std::to_string(j*n+i));
                }
                uint64_t meta=dst[n*dim];
                unsigned valid=meta>>32, span=static_cast<unsigned>(meta);
                require(valid==n-(gap<n) && span==n,top+" resident cadence");
                trace.write(reinterpret_cast<const char*>(dst.data()),used*8);
                std::cout<<top<<" round="<<round<<" rows="<<n<<" valid="<<valid
                         <<" cycles="<<span<<" words="<<n*dim<<" host_us="<<host_us<<std::endl;
            }
        }
    }
    trace.close();
    std::cout<<"HR_LOCAL_XRT_PASS "<<uuid.to_string()<<std::endl;
    return 0;
} catch (const std::exception& error) {
    std::cerr<<error.what()<<std::endl;
    return 1;
}
