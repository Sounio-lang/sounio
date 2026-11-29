// Independent twin: which unordered pairs of the 12 site types does a source fix?
// Written from the documented rules of molecular::forcefield (header comment), not from the .sio code.
// Types: 0 Ow 1 Na 2 Ca 3 Mg 4 Cl 5 Li 6 K 7 Sr 8 Ba 9 Rb 10 Cs 11 H2
#include <cstdio>
#include <set>
#include <utility>
static bool m19(int t){ return t==1||t==2||t==3||t==5||t==6; }   // Madrid-2019 cations
static bool ext(int t){ return t==9||t==10; }                    // Rb, Cs
static bool sourced(int a,int b){
  if(a>b) std::swap(a,b);
  if(a==b) return true;                                          // diagonal
  if(b==11) return true;                                         // H2: LB against every site
  // explicit: water-with-anything-but-H2, and chloride-with-cation
  if(a==0) return true;                                          // Ow with every ion (Madrid, Blazquez, Extended)
  if((a==4||b==4) && a!=0 && b!=11) return true;                // Cl with every cation
  // cation-cation
  if(m19(a)&&m19(b)) return true;                                // Madrid-2019 LB
  if((ext(a)&&(m19(b)||ext(b)))||(ext(b)&&m19(a))) return true;  // Extended LB
  if(a==7&&b==8) return true;                                    // Sr-Ba LB
  return false;                                                  // Sr/Ba with Li..Cs
}
int main(){
  int ok=0,no=0;
  for(int a=0;a<12;++a) for(int b=a;b<12;++b){
    if(sourced(a,b)){ std::printf("OK %d %d\n",a,b); ++ok; } else { std::printf("REF %d %d\n",a,b); ++no; }
  }
  std::printf("sourced=%d refused=%d\n",ok,no);
}
