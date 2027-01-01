// C++23 independent integer oracle for Sounio-generated typed-memory PTX.
// No CUDA SDK is needed: load the versioned driver entrypoints at runtime.
#include <array>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

using Ptr = std::uint64_t;
using Handle = void*;
#ifdef TEST_U64
using Word = std::uint64_t;
using Converted = std::uint32_t;
#else
using Word = std::uint32_t;
using Converted = std::uint64_t;
#endif

struct Driver {
    void* library = dlopen("libcuda.so.1", RTLD_NOW);
    template<class T> T symbol(const char* name) {
        if (!library) throw std::runtime_error("libcuda.so.1 unavailable");
        auto p = dlsym(library, name);
        if (!p) throw std::runtime_error(std::string("missing driver symbol: ") + name);
        return reinterpret_cast<T>(p);
    }
    int (*init)(unsigned) = symbol<decltype(init)>("cuInit");
    int (*device)(int*, int) = symbol<decltype(device)>("cuDeviceGet");
    int (*name)(char*, int, int) = symbol<decltype(name)>("cuDeviceGetName");
    int (*version)(int*) = symbol<decltype(version)>("cuDriverGetVersion");
    int (*context)(Handle*, unsigned, int) = symbol<decltype(context)>("cuCtxCreate_v2");
    int (*destroy)(Handle) = symbol<decltype(destroy)>("cuCtxDestroy_v2");
    int (*load)(Handle*, const void*, unsigned, int*, void**) = symbol<decltype(load)>("cuModuleLoadDataEx");
    int (*function)(Handle*, Handle, const char*) = symbol<decltype(function)>("cuModuleGetFunction");
    int (*unload)(Handle) = symbol<decltype(unload)>("cuModuleUnload");
    int (*alloc)(Ptr*, std::size_t) = symbol<decltype(alloc)>("cuMemAlloc_v2");
    int (*free)(Ptr) = symbol<decltype(free)>("cuMemFree_v2");
    int (*upload)(Ptr, const void*, std::size_t) = symbol<decltype(upload)>("cuMemcpyHtoD_v2");
    int (*download)(void*, Ptr, std::size_t) = symbol<decltype(download)>("cuMemcpyDtoH_v2");
    int (*launch)(Handle, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                  unsigned, Handle, void**, void**) = symbol<decltype(launch)>("cuLaunchKernel");
    int (*sync)() = symbol<decltype(sync)>("cuCtxSynchronize");
    int (*error)(int, const char**) = symbol<decltype(error)>("cuGetErrorName");
    void check(int rc, const char* operation) {
        if (rc == 0) return;
        const char* label = nullptr;
        error(rc, &label);
        throw std::runtime_error(std::string(operation) + ": " + (label ? label : "unknown") +
                                 " (" + std::to_string(rc) + ")");
    }
};

#include <bit>
#include <type_traits>
#include <limits>

struct Buffers {
    Driver& d;
    std::vector<Ptr> pointers;
    Ptr make(std::size_t bytes) {
        Ptr p = 0; d.check(d.alloc(&p, bytes), "alloc"); pointers.push_back(p); return p;
    }
    ~Buffers() { for (Ptr p : pointers) d.free(p); }
    template<class T> void put(Ptr p, const std::vector<T>& x) {
        d.check(d.upload(p, x.data(), x.size()*sizeof(T)), "upload");
    }
    template<class T> std::vector<T> get(Ptr p, std::size_t size) {
        std::vector<T> x(size); d.check(d.download(x.data(), p, size*sizeof(T)), "download"); return x;
    }
};

template<class T>
bool equal(const std::vector<T>& expected, const std::vector<T>& actual, const char* name, std::int64_t n) {
    if (expected.size()!=actual.size()) throw std::runtime_error("oracle length mismatch");
    for (std::size_t i=0; i<expected.size(); ++i) {
        if (expected[i]==actual[i]) continue;
        std::cerr << "MISMATCH buffer=" << name << " n=" << n << " index=" << i
                  << " expected=" << expected[i] << " actual=" << actual[i] << '\n';
        return false;
    }
    return true;
}

bool carry_test(Driver& d, Handle fn) {
    constexpr std::size_t size=130;
    constexpr std::uint32_t guard=0xa5c39e17u;
    constexpr std::uint64_t guard64=0x98765432d00df00dull;
    constexpr std::uint64_t radix=65536;
    constexpr std::array<std::uint32_t,8> words{0,1,65534,65535,65536,0x7fffffffu,0x80000000u,0xffffffffu};
    constexpr std::array<std::uint32_t,4> ins{0,1,65535,0xffffffffu};
    std::vector<std::array<std::uint32_t,3>> vectors;
    for (auto a:words) for (auto b:words) for(auto c:ins) vectors.push_back({a,b,c});
    Buffers buffers{d,{}};
    Ptr a=buffers.make(size*4), b=buffers.make(size*4), ci=buffers.make(size*4);
    Ptr digit=buffers.make(size*4), carry=buffers.make(size*8);
    unsigned cases=0;
    for (unsigned rep=0; rep<4; ++rep) for (std::int64_t n:{0,1,31,32,33,127,128}) {
        std::vector<std::uint32_t> av(size),bv(size),cv(size),expected_digit(size,guard);
        std::vector<std::uint64_t> expected_carry(size,guard64);
        for(std::size_t i=0; i<size; ++i) {
            const auto& v=vectors[(rep*128+i+vectors.size()-1)%vectors.size()];
            av[i]=v[0]; bv[i]=v[1]; cv[i]=v[2];
        }
        buffers.put(a,av); buffers.put(b,bv); buffers.put(ci,cv);
        buffers.put(digit,expected_digit); buffers.put(carry,expected_carry);
        Ptr pa=a+4,pb=b+4,pc=ci+4,pd=digit+4,po=carry+8;
        void* args[]{&n,&pa,&pb,&pc,&pd,&po};
        d.check(d.launch(fn,1,1,1,128,1,1,0,nullptr,args,nullptr),"launch carry");
        d.check(d.sync(),"sync carry");
        for(std::int64_t i=0;i<n;++i) {
            const std::uint64_t sum=std::uint64_t(av[i+1])+bv[i+1]+cv[i+1];
            // Independent division/remainder oracle, not the kernel's mask/shift.
            expected_digit[i+1]=static_cast<std::uint32_t>(sum%radix);
            expected_carry[i+1]=sum/radix;
            if(expected_digit[i+1]+radix*expected_carry[i+1]!=sum) throw std::runtime_error("oracle reconstruction");
        }
        if(!equal(av,buffers.get<std::uint32_t>(a,size),"a",n) ||
           !equal(bv,buffers.get<std::uint32_t>(b,size),"b",n) ||
           !equal(cv,buffers.get<std::uint32_t>(ci,size),"incoming",n) ||
           !equal(expected_digit,buffers.get<std::uint32_t>(digit,size),"digit",n) ||
           !equal(expected_carry,buffers.get<std::uint64_t>(carry,size),"carry",n)) return false;
        ++cases;
    }
    std::cout << "PASS carry cases=" << cases << " input_vectors=" << vectors.size()
              << " exact_digit_and_carry=1 sources_unchanged=1 guards_unchanged=1\n";
    return true;
}

template<class T>
bool bits_test(Driver& d, Handle fn) {
    using U=std::make_unsigned_t<T>;
    constexpr bool signed_word=std::is_signed_v<T>;
    constexpr unsigned width=8*sizeof(T);
    std::vector<unsigned> counts{0,1,16,31};
    if constexpr(sizeof(T)==8) { counts.push_back(32); counts.push_back(63); }
    const std::size_t stride=counts.size()+(signed_word?0:2), out_size=128*stride+2;
    const T guard=std::bit_cast<T>(static_cast<U>(0xa5c39e1787654321ull));
    constexpr U max=std::numeric_limits<U>::max();
    constexpr std::array<U,8> patterns{0,1,65535,65536,max/2,U(1)<<(width-1),max-1,max};
    Buffers buffers{d,{}};
    Ptr src=buffers.make(130*sizeof(T)),out=buffers.make(out_size*sizeof(T));
    unsigned cases=0;
    for(unsigned rep=0;rep<3;++rep) for(std::int64_t n:{0,1,31,32,33,127,128}) {
        std::vector<T> input(130),expected(out_size,guard);
        for(std::size_t i=0;i<input.size();++i) input[i]=std::bit_cast<T>(static_cast<U>(patterns[(i+rep)%patterns.size()]));
        buffers.put(src,input); buffers.put(out,expected);
        Ptr a=src+sizeof(T),b=out+sizeof(T);
        void* args[]{&n,&a,&b};
        d.check(d.launch(fn,1,1,1,128,1,1,0,nullptr,args,nullptr),"launch bits");
        d.check(d.sync(),"sync bits");
        for(std::int64_t i=0;i<n;++i) {
            const T v=input[i+1];
            std::size_t pos=1+static_cast<std::size_t>(i)*stride;
            // C++23 defines arithmetic signed right shift; every count is in range.
            for(unsigned count:counts) expected[pos++]=static_cast<T>(v>>count);
            if constexpr(!signed_word) {
                expected[pos++]=static_cast<T>(v<<16);
                expected[pos++]=static_cast<T>(v^static_cast<T>(65535));
            }
        }
        if(!equal(input,buffers.get<T>(src,input.size()),"source",n) ||
           !equal(expected,buffers.get<T>(out,out_size),"bit_outputs",n)) return false;
        ++cases;
    }
    std::cout << "PASS bits width=" << width << " signed=" << signed_word << " cases=" << cases
              << " exact_values=1 source_unchanged=1 guards_unchanged=1\n";
    return true;
}

int main(int argc,char** argv) {
    if(argc!=3) { std::cerr << "usage: driver kernel.ptx carry|u32|u64|i32|i64\n"; return 1; }
    try {
        const std::string mode=argv[2];
        if(mode!="carry"&&mode!="u32"&&mode!="u64"&&mode!="i32"&&mode!="i64") throw std::runtime_error("unknown mode");
        std::ifstream in(argv[1]);
        std::string ptx{std::istreambuf_iterator<char>(in),{}};
        if(ptx.empty()) throw std::runtime_error("empty or missing PTX");
        Driver d;
        d.check(d.init(0),"cuInit"); int device=0,version=0;
        d.check(d.device(&device,0),"cuDeviceGet"); d.check(d.version(&version),"driver version");
        std::array<char,256> name{}; d.check(d.name(name.data(),name.size(),device),"device name");
        std::cout << "DEVICE " << name.data() << " driver=" << version << '\n';
        Handle context=nullptr,module=nullptr,fn=nullptr;
        d.check(d.context(&context,0,device),"create context");
        std::array<char,8192> log{}; int options[]{5,6};
        void* values[]{log.data(),reinterpret_cast<void*>(log.size())};
        int rc=d.load(&module,ptx.c_str(),2,options,values);
        if(rc) std::cerr << "JIT_LOG " << log.data() << '\n';
        d.check(rc,"load module");
        d.check(d.function(&fn,module,mode=="carry"?"carry_word":"bit_words"),"find kernel");
        bool passed=false;
        if(mode=="carry") passed=carry_test(d,fn);
        else if(mode=="u32") passed=bits_test<std::uint32_t>(d,fn);
        else if(mode=="u64") passed=bits_test<std::uint64_t>(d,fn);
        else if(mode=="i32") passed=bits_test<std::int32_t>(d,fn);
        else if(mode=="i64") passed=bits_test<std::int64_t>(d,fn);
        d.check(d.unload(module),"unload"); d.check(d.destroy(context),"destroy context");
        return passed?0:2;
    } catch(const std::exception& e) { std::cerr << "DRIVER_ERROR " << e.what() << '\n'; return 1; }
}
