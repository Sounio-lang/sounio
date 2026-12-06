// Insert a paired clock read around nanoda's unmodified check_declar body.
// In single-worker mode its IndexMap iteration order is the NDJSON declaration order.
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Passes/PassPlugin.h>
using namespace llvm;

namespace {
struct DeclarationTimer : PassInfoMixin<DeclarationTimer> {
    PreservedAnalyses run(Module &mod, ModuleAnalysisManager &) {
        bool changed = false;
        for (Function &fn : mod) {
            if (fn.isDeclaration() || !fn.getName().contains("nanoda_lib") ||
                !fn.getName().contains("12check_declar17h") || fn.hasFnAttribute("p1-timed"))
                continue;
            fn.addFnAttr("p1-timed");
            IRBuilder<> builder(&*fn.getEntryBlock().getFirstInsertionPt());
            auto clock = mod.getOrInsertFunction("p1_nanos", builder.getInt64Ty());
            auto report = mod.getOrInsertFunction("p1_report", builder.getVoidTy(), builder.getInt64Ty());
            auto *start = builder.CreateCall(clock);
            for (BasicBlock &block : fn) {
                if (isa<ReturnInst>(block.getTerminator())) {
                    builder.SetInsertPoint(block.getTerminator());
                    builder.CreateCall(report, {start});
                }
            }
            changed = true;
        }
        return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }
};
}
extern "C" LLVM_ATTRIBUTE_WEAK PassPluginLibraryInfo llvmGetPassPluginInfo() {
    return {LLVM_PLUGIN_API_VERSION, "nanoda-declaration-timing", "1", [](PassBuilder &builder) {
        builder.registerPipelineStartEPCallback([](ModulePassManager &manager, OptimizationLevel) {
            manager.addPass(DeclarationTimer());
        });
    }};
}
