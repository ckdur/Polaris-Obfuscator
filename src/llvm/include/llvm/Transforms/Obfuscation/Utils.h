#include "llvm/IR/Function.h"
#include <string>
#include <vector>
using namespace llvm;
namespace polaris {
std::string readAnnotate(Function &f);
uint64_t getRandomNumber();
// -mllvm -polaris-seed=N (N != 0): fixed seed for every random choice, so
// the same input and flags give the same output.  0 (default): time-based.
unsigned polarisSeed();
unsigned int getUniqueNumber(std::vector<unsigned int> &rand_list);
void getRandomNoRepeat(unsigned upper_bound, unsigned size,
                       std::vector<unsigned> &result);
uint64_t getInverse(uint64_t a, uint64_t m);
void demoteRegisters(Function *f);
} // namespace polaris
